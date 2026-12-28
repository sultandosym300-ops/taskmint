"""Deterministic, evidence-bound research action planner.

This planner selects only among safe planning and review actions. It does not
dispatch experiments, infer scientific truth, or treat missing evidence as a
positive result.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

from research.gaps import detect_gaps
from research.orchestrator import Orchestrator
from research.session import SessionRepository, canonical


WEIGHTS = {
    "information_gain": 0.30,
    "scientific_relevance": 0.20,
    "falsifiability": 0.10,
    "feasibility": 0.30,
    "resource_cost": -0.10,
    "invalid_result_risk": -0.20,
}


class AutonomousResearchPlanner:
    """Rank candidate next actions using only the owner's persisted session."""

    def __init__(self, store):
        self.store = store

    def _snapshot(self, session_id):
        session = SessionRepository(self.store).get(session_id)
        repo = Orchestrator(self.store)
        hypotheses = repo.hypotheses(session_id)
        evidence = repo.evidence(session_id)
        gaps = detect_gaps(self.store, session_id)
        with self.store.conn() as db:
            experiments = [dict(row) for row in db.execute(
                "SELECT id,hypothesis,state,protocol_sha256 FROM research_experiments WHERE session=? AND owner=? ORDER BY id",
                (session_id, self.store.owner))]
        return session, hypotheses, evidence, gaps, experiments

    @staticmethod
    def _candidate(kind, title, evidence_ids, criteria, eligible, reason, requires_approval):
        score = sum(WEIGHTS[key] * float(criteria[key]) for key in WEIGHTS)
        return {"kind": kind, "title": title, "evidence_ids": sorted(set(evidence_ids)),
                "criteria": criteria, "score": round(score, 8), "eligible": bool(eligible),
                "reason": reason, "requires_approval": bool(requires_approval)}

    def plan_next(self, session_id):
        session, hypotheses, evidence, gaps, experiments = self._snapshot(session_id)
        snapshot = {"session_id": session_id, "state": session["state"], "mode": session["mode"],
                    "goal": session["goal"], "budget_limit": session["budget_limit"],
                    "budget_reserved": session["budget_reserved"], "budget_consumed": session["budget_consumed"],
                    "budget_overrun": session["budget_overrun"], "hypotheses": hypotheses,
                    "evidence": [{"id": row["id"], "sha256": row["sha256"], "kind": row["kind"]} for row in evidence],
                    "gaps": gaps, "experiments": experiments}
        digest = hashlib.sha256(canonical(snapshot).encode()).hexdigest()
        decision_id = "planner-" + digest
        with self.store.conn() as db:
            existing = db.execute("SELECT payload,sha256 FROM research_session_events WHERE session=? AND event_id=? AND actor='research-planner'",
                                  (session_id, decision_id)).fetchone()
        if existing:
            if hashlib.sha256(existing["payload"].encode()).hexdigest() != existing["sha256"]:
                raise ValueError("Planner decision ledger integrity check failed")
            return json.loads(existing["payload"])

        actions = []
        if session["state"] in {"COMPLETED", "CANCELLED", "STOPPED", "FAILED"}:
            actions.append(self._candidate("STOP", "Session is terminal", [],
                {"information_gain": 0, "scientific_relevance": 0, "falsifiability": 0,
                 "feasibility": 1, "resource_cost": 0, "invalid_result_risk": 0}, True,
                "Terminal session states cannot schedule more work.", False))
        elif session["budget_overrun"]:
            actions.append(self._candidate("REQUEST_REVIEW", "Review recorded budget overrun", [],
                {"information_gain": .2, "scientific_relevance": .5, "falsifiability": .2,
                 "feasibility": 1, "resource_cost": 0, "invalid_result_risk": .1}, True,
                "The persisted session is blocked after an actual resource overrun.", True))
        elif not hypotheses:
            actions.append(self._candidate("DEFINE_HYPOTHESIS", "Define a falsifiable hypothesis", [],
                {"information_gain": .5, "scientific_relevance": 1, "falsifiability": .5,
                 "feasibility": 1, "resource_cost": 0, "invalid_result_risk": .1}, True,
                "The session has an objective but no persisted hypothesis. The planner will not invent a scientific claim.", True))
        else:
            for hypothesis in hypotheses:
                hid = hypothesis["id"]
                linked = [row for row in experiments if row["hypothesis"] == hid]
                if not linked:
                    if not session.get("constraints", {}).get("source_snapshot_id"):
                        actions.append(self._candidate("CAPTURE_SOURCE_SNAPSHOT", "Capture an immutable source snapshot", [hid],
                            {"information_gain": .15, "scientific_relevance": .3, "falsifiability": .2,
                             "feasibility": 1, "resource_cost": .05, "invalid_result_risk": 0}, True,
                            "A source snapshot is required before a replayable protocol can be registered.", session["mode"] == "ASSISTED"))
                    actions.append(self._candidate("DESIGN_EXPERIMENT", "Design an experiment for the persisted hypothesis", [hid],
                        {"information_gain": .9, "scientific_relevance": 1, "falsifiability": 1,
                         "feasibility": 0, "resource_cost": .7, "invalid_result_risk": 1}, False,
                        "No verified independent sampling-unit and variance basis is available; execution is also gated on an isolated holdout evaluator.", True))
                else:
                    completed = [row for row in linked if row["state"] == "COMPLETED"]
                    if completed:
                        covered = {item["payload"].get("source_experiment") for item in evidence
                                   if item["kind"] == "STATISTICAL_RESULT"}
                        for experiment in completed:
                            if experiment["id"] not in covered:
                                actions.append(self._candidate("ANALYZE_SAVED_EXPERIMENT", "Analyze persisted replicate metrics", [hid, experiment["id"]],
                                    {"information_gain": .7, "scientific_relevance": .8, "falsifiability": .8,
                                     "feasibility": .4, "resource_cost": .1, "invalid_result_risk": .6}, False,
                                    "A stored-run analysis path does not yet verify independent units, power, or a confirmatory design.", True))
            if not actions:
                actions.append(self._candidate("REQUEST_REVIEW", "Review unresolved evidence gaps", [h["id"] for h in hypotheses],
                    {"information_gain": .2, "scientific_relevance": .5, "falsifiability": .2,
                     "feasibility": 1, "resource_cost": 0, "invalid_result_risk": .1}, True,
                    "No further eligible action is available under the verified capabilities.", True))

        actions.sort(key=lambda row: (-row["score"], row["kind"], row["evidence_ids"]))
        selected = next((row for row in actions if row["eligible"]), None)
        result = {"schema": "taskmint.research-planner-decision.v1", "decision_id": decision_id,
                  "session_id": session_id, "snapshot_sha256": digest,
                  "created_at": datetime.now(timezone.utc).isoformat(), "criteria_weights": WEIGHTS,
                  "candidates": actions, "selected_action": selected,
                  "rejected_alternatives": [row for row in actions if row is not selected],
                  "execution_dispatched": False,
                  "reason": "Planner decisions are advisory until worker dispatch, evaluator isolation, and scientific validation pass acceptance."}
        payload = canonical(result)
        sha = hashlib.sha256(payload.encode()).hexdigest()
        with self.store.conn() as db:
            db.execute("BEGIN IMMEDIATE")
            # Recheck after acquiring the write lock so concurrent identical requests
            # cannot append duplicate decisions for the same persisted snapshot.
            prior = db.execute("SELECT payload,sha256 FROM research_session_events WHERE session=? AND event_id=? AND actor='research-planner'",
                               (session_id, decision_id)).fetchone()
            if prior:
                if hashlib.sha256(prior["payload"].encode()).hexdigest() != prior["sha256"]:
                    raise ValueError("Planner decision ledger integrity check failed")
                return json.loads(prior["payload"])
            db.execute("INSERT INTO research_session_events(session,event_id,at,from_state,to_state,actor,payload,sha256) VALUES (?,?,?,?,?,?,?,?)",
                       (session_id, decision_id, result["created_at"], None, None, "research-planner", payload, sha))
        return result
