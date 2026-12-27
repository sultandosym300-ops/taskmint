"""Transactional Phase 5 planning, identity, reservations, and evidence ledger."""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import time
from uuid import uuid4

from backend.store import now
from research.design import validate_protocol
from research.session import canonical


class Orchestrator:
    def __init__(self, store):
        self.store = store

    def _session(self, db, ident):
        row = db.execute("SELECT * FROM research_sessions WHERE id=? AND owner=?", (ident, self.store.owner)).fetchone()
        if row is None:
            raise KeyError("Research session not found")
        return row

    @staticmethod
    def _append_session_event(db, session, event_id, payload, actor="system"):
        encoded = canonical(payload)
        digest = hashlib.sha256(encoded.encode()).hexdigest()
        db.execute("INSERT INTO research_session_events(session,event_id,at,from_state,to_state,actor,payload,sha256) VALUES (?,?,?,?,?,?,?,?)",
                   (session, event_id, now(), None, None, actor, encoded, digest))

    def recover_expired_all(self):
        """Startup fence for all expired Phase 5 leases; never resumes a trial."""
        with self.store.conn() as db:
            db.execute("BEGIN IMMEDIATE")
            expired = db.execute("SELECT id FROM research_attempts WHERE state='LEASED' AND lease_expires<=?", (time.time(),)).fetchall()
            for item in expired:
                attempt = item["id"]
                checkpoint = db.execute("SELECT payload,sha256,fencing FROM research_checkpoints WHERE attempt=? ORDER BY sequence DESC LIMIT 1", (attempt,)).fetchone()
                current = db.execute("SELECT fencing FROM research_attempts WHERE id=?", (attempt,)).fetchone()[0]
                valid = bool(checkpoint and hashlib.sha256(checkpoint["payload"]).hexdigest() == checkpoint["sha256"] and checkpoint["fencing"] == current)
                db.execute("UPDATE research_attempts SET state='NEEDS_REVIEW',fencing=fencing+1,worker=NULL,lease_expires=NULL WHERE id=? AND state='LEASED'", (attempt,))
            return {"expired_attempts": len(expired), "resume_supported": False}

    def add_hypothesis(self, session, assertion, independent, dependent, control, expected_direction,
                       practical_threshold, alternatives=(), required_replicates=5, status="DRAFT", supersedes=None):
        if status != "DRAFT":
            raise ValueError("New hypothesis versions must begin in DRAFT")
        if not all(isinstance(v, str) and v.strip() for v in (assertion, independent, dependent, control)):
            raise ValueError("Falsifiable assertion, variables, and control are required")
        if expected_direction not in {"lower", "higher"} or not isinstance(practical_threshold, (int, float)) or practical_threshold <= 0:
            raise ValueError("A positive practical effect threshold and direction are required")
        if type(required_replicates) is not int or required_replicates < 5:
            raise ValueError("At least five independent replicates must be planned")
        ident = uuid4().hex
        payload = {"assertion": assertion.strip(), "independent_variable": independent.strip(), "dependent_variable": dependent.strip(),
                   "control": control.strip(), "expected_direction": expected_direction,
                   "practical_effect_threshold": float(practical_threshold), "alternative_explanations": list(alternatives),
                   "required_replicates": required_replicates, "confirmation_criteria": "predeclared effect direction, threshold and independent observations",
                   "rejection_criteria": "effect interval excludes the predeclared direction by the practical threshold"}
        encoded, digest = canonical(payload), hashlib.sha256(canonical(payload).encode()).hexdigest()
        with self.store.conn() as db:
            db.execute("BEGIN IMMEDIATE")
            row = self._session(db, session)
            if supersedes:
                prior = db.execute("SELECT id FROM research_hypotheses WHERE id=? AND session=? AND owner=?", (supersedes, session, self.store.owner)).fetchone()
                if prior is None:
                    raise KeyError("Superseded hypothesis version not found")
            version = db.execute("SELECT COALESCE(MAX(version),0)+1 FROM research_hypotheses WHERE session=?", (session,)).fetchone()[0]
            stamp = now()
            db.execute("INSERT INTO research_hypotheses VALUES (?,?,?,?,?,?,?,?,?)", (ident, session, self.store.owner, version, "DRAFT", encoded, digest, supersedes, stamp))
            event = canonical({"initial": True})
            db.execute("INSERT INTO research_hypothesis_events(hypothesis,status,actor,evidence,at,sha256) VALUES (?,?,?,?,?,?)",
                       (ident, "DRAFT", self.store.owner, event, stamp, hashlib.sha256(event.encode()).hexdigest()))
        return {"id": ident, "session": session, "version": version, "status": "DRAFT", **payload, "sha256": digest}

    def hypotheses(self, session):
        with self.store.conn() as db:
            self._session(db, session)
            rows = db.execute("SELECT * FROM research_hypotheses WHERE session=? AND owner=? ORDER BY version", (session, self.store.owner)).fetchall()
        result = []
        for row in rows:
            item = dict(row) | {"payload": json.loads(row["payload"])}
            with self.store.conn() as db:
                latest = db.execute("SELECT status FROM research_hypothesis_events WHERE hypothesis=? ORDER BY seq DESC LIMIT 1", (row["id"],)).fetchone()
            if latest:
                item["status"] = latest["status"]
            result.append(item)
        return result

    def transition_hypothesis(self, hypothesis, target, evidence=None):
        allowed = {"DRAFT": {"PROPOSED", "ABANDONED"}, "PROPOSED": {"APPROVED", "ABANDONED"},
                   "APPROVED": {"TESTING", "ABANDONED"}, "TESTING": {"SUPPORTED", "REJECTED", "INCONCLUSIVE", "CONFLICTING_EVIDENCE", "ABANDONED"},
                   "SUPPORTED": set(), "REJECTED": set(), "INCONCLUSIVE": set(), "CONFLICTING_EVIDENCE": set(), "ABANDONED": set()}
        with self.store.conn() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT h.*,s.session FROM research_hypotheses h JOIN research_sessions s ON s.id=h.session WHERE h.id=? AND h.owner=?", (hypothesis, self.store.owner)).fetchone()
            if not row:
                raise KeyError("Hypothesis not found")
            latest = db.execute("SELECT status FROM research_hypothesis_events WHERE hypothesis=? ORDER BY seq DESC LIMIT 1", (hypothesis,)).fetchone()[0]
            if target not in allowed.get(latest, set()):
                raise ValueError(f"Illegal hypothesis transition {latest} -> {target}")
            evidence = evidence or {}
            if target == "TESTING":
                ready = db.execute("SELECT 1 FROM research_experiments WHERE hypothesis=? AND session=? AND state IN ('RUNNING','COMPLETED') LIMIT 1", (hypothesis, row["session"])).fetchone()
                if not ready:
                    raise ValueError("A hypothesis can enter TESTING only after an accepted experiment is actually dispatched")
            if target in {"SUPPORTED", "REJECTED", "INCONCLUSIVE", "CONFLICTING_EVIDENCE"}:
                ev = db.execute("SELECT payload FROM research_evidence WHERE id=? AND session=? AND owner=?", (evidence.get("evidence_id"), row["session"], self.store.owner)).fetchone()
                if not ev:
                    raise ValueError("Scientific conclusion requires persisted evidence")
                data = json.loads(ev["payload"])
                if data.get("analysis_status") not in {"ANALYZED", "INSUFFICIENT_DATA"} or data.get("hypothesis_status") != target:
                    raise ValueError("Requested status does not match deterministic evidence classification")
            encoded = canonical(evidence)
            db.execute("INSERT INTO research_hypothesis_events(hypothesis,status,actor,evidence,at,sha256) VALUES (?,?,?,?,?,?)",
                       (hypothesis, target, self.store.owner, encoded, now(), hashlib.sha256(encoded.encode()).hexdigest()))
            return {"hypothesis": hypothesis, "from": latest, "status": target}

    def create_experiment(self, session, protocol, source_snapshot_available=False, hypothesis=None, idempotency_key=None):
        verified_variance_ids = set()
        with self.store.conn() as db:
            self._session(db, session)
            for row in db.execute("SELECT id,kind,payload,sha256 FROM research_evidence WHERE session=? AND owner=?", (session, self.store.owner)):
                if hashlib.sha256(row["payload"].encode()).hexdigest() != row["sha256"]:
                    raise ValueError("Evidence ledger integrity check failed")
                if row["kind"] != "STATISTICAL_RESULT":
                    continue
                evidence = json.loads(row["payload"])
                if (evidence.get("independent_unit_count", 0) >= 5 and
                        isinstance(evidence.get("paired_sd"), (int, float)) and evidence["paired_sd"] > 0 and
                        evidence.get("analysis_status") == "ANALYZED"):
                    verified_variance_ids.add(row["id"])
        check = validate_protocol(protocol, source_snapshot_available, verified_variance_ids)
        if not check["valid"]:
            return {"status": "REJECTED_PREFLIGHT", "errors": check["errors"], "protocol_sha256": check["protocol_sha256"]}
        experiment_key = check["protocol_sha256"]
        ident = hashlib.sha256(f"{session}:{experiment_key}".encode()).hexdigest()[:32]
        idempotency_key = idempotency_key or experiment_key
        encoded = canonical(protocol)
        with self.store.conn() as db:
            db.execute("BEGIN IMMEDIATE")
            self._session(db, session)
            snapshot_id = protocol.get("source_manifest", {}).get("source_snapshot_id")
            source = db.execute("SELECT sha256,manifest,payload FROM research_source_snapshots WHERE id=? AND session=? AND owner=?", (snapshot_id, session, self.store.owner)).fetchone()
            if source is None or hashlib.sha256(source["payload"]).hexdigest() != source["sha256"]:
                raise ValueError("Protocol must bind to an owner-scoped, byte-verified source snapshot")
            declared = protocol["source_manifest"].get("sha256")
            if declared != source["sha256"]:
                raise ValueError("Protocol source manifest does not match stored source snapshot")
            prior = db.execute("SELECT * FROM research_experiments WHERE session=? AND experiment_key=?", (session, experiment_key)).fetchone()
            if prior:
                if prior["protocol"] != encoded:
                    raise ValueError("Experiment identity collision")
                return {**dict(prior), "replayed": True, "execution_available": False,
                        "blocked_reason": "The isolated sealed-evaluation worker has not passed acceptance; no benchmark job was queued."}
            if hypothesis:
                h = db.execute("SELECT id FROM research_hypotheses WHERE id=? AND session=? AND owner=?", (hypothesis, session, self.store.owner)).fetchone()
                if not h:
                    raise KeyError("Hypothesis version not found")
            dependencies = protocol.get("dependencies", [])
            states = []
            for dependency in dependencies:
                dep = db.execute("SELECT state FROM research_experiments WHERE id=? AND session=? AND owner=?", (dependency, session, self.store.owner)).fetchone()
                if not dep:
                    raise ValueError("Experiment dependency is missing or belongs to another session")
                states.append(dep["state"])
            state = "READY" if all(value == "COMPLETED" for value in states) else "WAITING_DEPENDENCY"
            db.execute("INSERT INTO research_experiments VALUES (?,?,?,?,?,?,?,?,?)", (ident, session, self.store.owner, hypothesis,
                       experiment_key, encoded, experiment_key, state, now()))
            rep_count = len(protocol["seeds"])
            reserve = {"max_experiments": 1, "max_trials": rep_count * protocol["trials"], "cpu_seconds": rep_count * protocol["seconds"],
                       "wall_seconds": rep_count * protocol["seconds"], "memory_bytes": int(protocol.get("memory_bytes", 0)), "max_concurrent_jobs": 1}
            self._reserve_db(db, session, idempotency_key, reserve, ident)
            for seed in protocol["seeds"]:
                repkey = hashlib.sha256(canonical({"seed": seed, "dataset": protocol["datasets"], "protocol": experiment_key}).encode()).hexdigest()
                repid = hashlib.sha256(f"{ident}:{repkey}".encode()).hexdigest()[:32]
                db.execute("INSERT INTO research_replicates(id,experiment,replicate_key,seed) VALUES (?,?,?,?)", (repid, ident, repkey, seed))
        return {"id": ident, "session": session, "protocol_sha256": experiment_key, "state": state, "replayed": False,
                "replicates": len(protocol["seeds"]), "reservation": reserve, "dependencies": dependencies,
                "execution_available": False,
                "blocked_reason": "The isolated sealed-evaluation worker has not passed acceptance; no benchmark job was queued."}

    def capture_source(self, session, root):
        from research.reproducibility import capture_source_snapshot
        payload, manifest = capture_source_snapshot(root)
        encoded = canonical(manifest)
        ident = uuid4().hex
        with self.store.conn() as db:
            db.execute("BEGIN IMMEDIATE")
            self._session(db, session)
            prior = db.execute("SELECT id,manifest,sha256,length(payload) bytes FROM research_source_snapshots WHERE session=? AND owner=? AND sha256=?", (session, self.store.owner, manifest["snapshot_sha256"])).fetchone()
            if prior:
                return dict(prior) | {"replayed": True}
            db.execute("INSERT INTO research_source_snapshots VALUES (?,?,?,?,?,?,?)", (ident, session, self.store.owner, encoded,
                       manifest["snapshot_sha256"], payload, now()))
        return {"id": ident, "manifest": manifest, "sha256": manifest["snapshot_sha256"], "bytes": len(payload), "replayed": False}

    def source_snapshot(self, session, ident):
        with self.store.conn() as db:
            self._session(db, session)
            row = db.execute("SELECT * FROM research_source_snapshots WHERE id=? AND session=? AND owner=?", (ident, session, self.store.owner)).fetchone()
        if not row:
            raise KeyError("Source snapshot not found")
        payload = bytes(row["payload"])
        if hashlib.sha256(payload).hexdigest() != row["sha256"]:
            raise ValueError("Source snapshot integrity check failed")
        return {"id": ident, "sha256": row["sha256"], "manifest": json.loads(row["manifest"]), "payload": payload}

    def _reserve_db(self, db, session, key, amount, experiment=None):
        row = self._session(db, session)
        if row["budget_overrun"]:
            raise ValueError("Session is blocked after a recorded budget overrun and requires review")
        old = db.execute("SELECT * FROM research_budget_reservations WHERE session=? AND idempotency_key=?", (session, key)).fetchone()
        encoded = canonical(amount)
        if old:
            if old["reserved"] != encoded:
                raise ValueError("Budget idempotency key reused with a different reservation")
            return dict(old)
        limits = json.loads(row["budget_limit"])
        active = db.execute("SELECT reserved,consumed,state FROM research_budget_reservations WHERE session=?", (session,)).fetchall()
        totals = {k: 0.0 for k in limits}
        committed = json.loads(row["budget_consumed"])
        for keyname, val in committed.items():
            if keyname not in {"memory_bytes", "max_concurrent_jobs"}:
                totals[keyname] += val
        for item in active:
            if item["state"] not in {"RELEASED", "CLOSED"}:
                reserve, consumed = json.loads(item["reserved"]), json.loads(item["consumed"])
                for keyname in limits:
                    totals[keyname] += max(reserve.get(keyname, 0), consumed.get(keyname, 0))
        for keyname, val in amount.items():
            if keyname in {"memory_bytes", "max_concurrent_jobs"}:
                totals[keyname] = sum(max(json.loads(item["reserved"]).get(keyname, 0), json.loads(item["consumed"]).get(keyname, 0))
                                      for item in active if item["state"] not in {"RELEASED", "CLOSED"})
            if totals[keyname] + val > limits[keyname]:
                raise ValueError(f"Session budget exceeded: {keyname}")
        rid = uuid4().hex
        stamp = now()
        db.execute("INSERT INTO research_budget_reservations(id,session,experiment,idempotency_key,reserved,state,created,updated) VALUES (?,?,?,?,?,'RESERVED',?,?)",
                   (rid, session, experiment, key, encoded, stamp, stamp))
        rows = db.execute("SELECT reserved FROM research_budget_reservations WHERE session=? AND state NOT IN ('RELEASED','CLOSED')", (session,)).fetchall()
        active_totals = {name: sum(json.loads(item["reserved"]).get(name, 0) for item in rows) for name in limits}
        db.execute("UPDATE research_sessions SET budget_reserved=?,updated=? WHERE id=?", (canonical(active_totals), stamp, session))
        self._append_session_event(db, session, f"budget-reserved-{rid}", {"reservation_id": rid, "idempotency_key": key,
            "experiment_id": experiment, "reserved": amount})
        return {"id": rid, "state": "RESERVED", "reserved": amount}

    def reserve(self, session, amount, idempotency_key):
        if set(amount) != {"max_experiments", "max_trials", "cpu_seconds", "wall_seconds", "memory_bytes", "max_concurrent_jobs"}:
            raise ValueError("Reservation must specify the complete resource envelope")
        with self.store.conn() as db:
            db.execute("BEGIN IMMEDIATE")
            return self._reserve_db(db, session, idempotency_key, amount)

    def reconcile(self, session, reservation, actual, terminated=True):
        with self.store.conn() as db:
            db.execute("BEGIN IMMEDIATE")
            sess = self._session(db, session)
            row = db.execute("SELECT * FROM research_budget_reservations WHERE id=? AND session=?", (reservation, session)).fetchone()
            if not row:
                raise KeyError("Budget reservation not found")
            if not terminated:
                raise RuntimeError("Cannot release budget while worker termination is unverified")
            reserved = json.loads(row["reserved"])
            if any(not isinstance(v, (int, float)) or v < 0 for v in actual.values()):
                raise ValueError("Actual resource consumption must be non-negative")
            prior_total = json.loads(sess["budget_consumed"])
            actual_full = {k: actual.get(k, 0) for k in reserved}
            cumulative = {k: prior_total.get(k, 0) + actual_full[k] for k in reserved}
            for noncumulative in ("memory_bytes", "max_concurrent_jobs"):
                cumulative[noncumulative] = max(prior_total.get(noncumulative, 0), actual_full[noncumulative]) if noncumulative == "memory_bytes" else 0
            overrun = any(actual_full[k] > reserved[k] for k in reserved if k != "max_concurrent_jobs")
            db.execute("UPDATE research_budget_reservations SET consumed=?,state='CLOSED',updated=? WHERE id=?", (canonical(actual_full), now(), reservation))
            active = db.execute("SELECT reserved FROM research_budget_reservations WHERE session=? AND state NOT IN ('RELEASED','CLOSED')", (session,)).fetchall()
            reserved_total = {k: sum(json.loads(item["reserved"]).get(k, 0) for item in active) for k in reserved}
            old_state = sess["state"]
            new_state = "NEEDS_REVIEW" if overrun and old_state not in {"COMPLETED", "CANCELLED", "STOPPED", "FAILED"} else old_state
            state_changed = new_state != old_state
            db.execute("UPDATE research_sessions SET budget_consumed=?,budget_reserved=?,budget_overrun=MAX(budget_overrun,?),state=?,state_version=state_version+?,updated=? WHERE id=?",
                       (canonical(cumulative), canonical(reserved_total), int(overrun), new_state, int(state_changed), now(), session))
            self._append_session_event(db, session, f"budget-reconciled-{reservation}", {"reservation_id": reservation,
                "actual": actual_full, "cumulative_consumed": cumulative, "overrun": overrun})
            if state_changed:
                encoded_state = canonical({"reason": "actual resource use exceeded reservation", "reservation_id": reservation})
                db.execute("INSERT INTO research_session_events(session,event_id,at,from_state,to_state,actor,payload,sha256) VALUES (?,?,?,?,?,?,?,?)",
                           (session, f"budget-overrun-state-{reservation}", now(), old_state, new_state, "system", encoded_state, hashlib.sha256(encoded_state.encode()).hexdigest()))
            return {"consumed": cumulative, "reservation_consumed": actual_full, "overrun": overrun, "state": new_state}

    def release_reservation(self, session, reservation, reason, worker_terminated=False):
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("A release reason is required")
        with self.store.conn() as db:
            db.execute("BEGIN IMMEDIATE")
            self._session(db, session)
            row = db.execute("SELECT * FROM research_budget_reservations WHERE id=? AND session=?", (reservation, session)).fetchone()
            if not row:
                raise KeyError("Budget reservation not found")
            if row["state"] == "CLOSED":
                return {"state": "CLOSED", "released": False}
            if row["state"] == "RUNNING" and not worker_terminated:
                raise RuntimeError("Cannot release a running reservation until process-tree termination is verified")
            if row["state"] not in {"RESERVED", "RUNNING"}:
                return {"state": row["state"], "released": False}
            db.execute("UPDATE research_budget_reservations SET state='RELEASED',updated=? WHERE id=?", (now(), reservation))
            # The event stream records why; reservation rows themselves remain auditable.
            stamp = now()
            payload = canonical({"reservation": reservation, "reason": reason, "worker_terminated": worker_terminated})
            db.execute("INSERT INTO research_session_events(session,event_id,at,from_state,to_state,actor,payload,sha256) VALUES (?,?,?,?,?,?,?,?)",
                       (session, f"budget-release-{reservation}", stamp, None, None, self.store.owner, payload, hashlib.sha256(payload.encode()).hexdigest()))
            active = db.execute("SELECT reserved FROM research_budget_reservations WHERE session=? AND state NOT IN ('RELEASED','CLOSED')", (session,)).fetchall()
            limits = json.loads(self._session(db, session)["budget_limit"])
            remaining = {key: sum(json.loads(item["reserved"]).get(key, 0) for item in active) for key in limits}
            db.execute("UPDATE research_sessions SET budget_reserved=?,updated=? WHERE id=?", (canonical(remaining), stamp, session))
            return {"state": "RELEASED", "released": True}

    def account_unknown_crash(self, session, reservation):
        """Charge the reserved envelope when actual consumption cannot be recovered."""
        with self.store.conn() as db:
            row = db.execute("SELECT reserved FROM research_budget_reservations WHERE id=? AND session=?", (reservation, session)).fetchone()
        if not row:
            raise KeyError("Budget reservation not found")
        return self.reconcile(session, reservation, json.loads(row["reserved"]), terminated=True)

    def add_evidence(self, session, kind, payload):
        allowed = {"DIRECT_OBSERVATION", "STATISTICAL_RESULT", "REPRODUCIBILITY_RESULT", "INTERPRETATION", "EXTERNAL_EVIDENCE", "UNVERIFIED_CLAIM"}
        if kind not in allowed or not isinstance(payload, dict):
            raise ValueError("Invalid evidence type or payload")
        payload = dict(payload)
        if kind in {"DIRECT_OBSERVATION", "STATISTICAL_RESULT", "REPRODUCIBILITY_RESULT"} and not payload.get("source_experiment"):
            raise ValueError("Measured evidence requires a source experiment reference")
        if kind in {"DIRECT_OBSERVATION", "STATISTICAL_RESULT", "REPRODUCIBILITY_RESULT"}:
            exp_id = payload["source_experiment"]
            with self.store.conn() as db:
                exp = db.execute("SELECT * FROM research_experiments WHERE id=? AND session=? AND owner=? AND state='COMPLETED'", (exp_id, session, self.store.owner)).fetchone()
                if not exp:
                    raise ValueError("Measured evidence can only reference a completed experiment")
                if kind == "DIRECT_OBSERVATION":
                    ids = payload.get("replicate_ids")
                    if not isinstance(ids, list) or not ids:
                        raise ValueError("Direct observation must identify completed replicate records")
                    observations = []
                    for repid in ids:
                        row = db.execute("SELECT id,replicate_key,result,state FROM research_replicates WHERE id=? AND experiment=?", (repid, exp_id)).fetchone()
                        if not row or row["state"] != "COMPLETED" or row["result"] is None:
                            raise ValueError("Direct observation references a missing or incomplete replicate")
                        observations.append({"replicate_id": row["id"], "replicate_key": row["replicate_key"], "result": json.loads(row["result"])})
                    payload = {"source_experiment": exp_id, "observations": observations,
                               "protocol_sha256": exp["protocol_sha256"], "claim": "Persisted direct observations"}
                elif kind == "STATISTICAL_RESULT":
                    protocol = json.loads(exp["protocol"])
                    analysis_plan = protocol["analysis"]
                    reps = db.execute("SELECT id,result FROM research_replicates WHERE experiment=? AND state='COMPLETED' ORDER BY seed", (exp_id,)).fetchall()
                    rows = []
                    for rep in reps:
                        result = json.loads(rep["result"])
                        arms = result.get("arms")
                        if not isinstance(arms, dict):
                            raise ValueError("Replicate result lacks persisted arm metrics")
                        for arm, value in arms.items():
                            rows.append({"replicate_id": rep["id"], "arm": arm, "value": value})
                    from research.validation import analyze_paired_continuous
                    if analysis_plan["template"] != "paired_continuous_t_v1":
                        raise ValueError("This persisted-run evidence builder does not yet support the declared template")
                    analysis = analyze_paired_continuous(rows, analysis_plan["control_arm"], analysis_plan["primary_arm"], analysis_plan["practical_effect_threshold"])
                    hypothesis_status = "INCONCLUSIVE"
                    if exp["hypothesis"]:
                        # Seed repeats on the same dataset/split family are not population-level independent units.
                        hypothesis_status = "INCONCLUSIVE"
                    payload = {"source_experiment": exp_id, "analysis_plan": analysis_plan, "analysis": analysis,
                               "analysis_status": analysis["status"], "hypothesis_status": hypothesis_status,
                               "protocol_sha256": exp["protocol_sha256"], "claim": "Preregistered paired comparison; seed repeats are conditional and not independent population replicates"}
        encoded = canonical(payload)
        digest = hashlib.sha256(encoded.encode()).hexdigest()
        ident = uuid4().hex
        with self.store.conn() as db:
            db.execute("BEGIN IMMEDIATE")
            self._session(db, session)
            experiment = payload.get("source_experiment")
            if experiment and not db.execute("SELECT 1 FROM research_experiments WHERE id=? AND session=?", (experiment, session)).fetchone():
                raise ValueError("Evidence references an unknown experiment")
            db.execute("INSERT INTO research_evidence VALUES (?,?,?,?,?,?,?)", (ident, session, self.store.owner, kind, encoded, digest, now()))
        return {"id": ident, "kind": kind, "sha256": digest, "payload": payload}

    def evidence(self, session):
        with self.store.conn() as db:
            self._session(db, session)
            rows = db.execute("SELECT * FROM research_evidence WHERE session=? AND owner=? ORDER BY created,id", (session, self.store.owner)).fetchall()
        result = []
        for row in rows:
            if hashlib.sha256(row["payload"].encode()).hexdigest() != row["sha256"]:
                raise ValueError("Evidence ledger integrity check failed")
            result.append({**dict(row), "payload": json.loads(row["payload"])})
        return result

    def release_ready_dependencies(self, session):
        with self.store.conn() as db:
            db.execute("BEGIN IMMEDIATE")
            self._session(db, session)
            rows = db.execute("SELECT id,protocol FROM research_experiments WHERE session=? AND owner=? AND state='WAITING_DEPENDENCY'", (session, self.store.owner)).fetchall()
            ready, blocked = [], []
            for row in rows:
                dependencies = json.loads(row["protocol"]).get("dependencies", [])
                states = [db.execute("SELECT state FROM research_experiments WHERE id=? AND session=?", (dep, session)).fetchone()[0] for dep in dependencies]
                if any(state in {"FAILED", "NEEDS_REVIEW", "CANCELLED"} for state in states):
                    db.execute("UPDATE research_experiments SET state='NEEDS_REVIEW' WHERE id=?", (row["id"],))
                    blocked.append(row["id"])
                elif all(state == "COMPLETED" for state in states):
                    db.execute("UPDATE research_experiments SET state='READY' WHERE id=? AND state='WAITING_DEPENDENCY'", (row["id"],))
                    ready.append(row["id"])
            return {"ready": ready, "blocked": blocked}

    def enqueue_replicates(self, experiment):
        """Create one durable attempt per queued replicate; retries retain replicate identity."""
        with self.store.conn() as db:
            db.execute("BEGIN IMMEDIATE")
            exp = db.execute("SELECT id,session,owner,state FROM research_experiments WHERE id=? AND owner=?", (experiment, self.store.owner)).fetchone()
            if not exp:
                raise KeyError("Experiment not found")
            if exp["state"] not in {"READY", "RUNNING"}:
                raise ValueError("Experiment is not dispatchable")
            reps = db.execute("SELECT * FROM research_replicates WHERE experiment=? AND state='QUEUED' ORDER BY seed", (experiment,)).fetchall()
            created = []
            stamp = now()
            for rep in reps:
                aid = uuid4().hex
                db.execute("INSERT INTO research_attempts(id,replicate,attempt_no,state,created) VALUES (?,?,1,'QUEUED',?)", (aid, rep["id"], stamp))
                created.append({"attempt_id": aid, "replicate_id": rep["id"], "seed": rep["seed"], "attempt_no": 1})
            db.execute("UPDATE research_experiments SET state='RUNNING' WHERE id=?", (experiment,))
            return created

    def claim_attempt(self, attempt, worker, lease_seconds=30):
        if not worker or lease_seconds < 1 or lease_seconds > 300:
            raise ValueError("Worker and bounded lease duration are required")
        with self.store.conn() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT a.*,e.owner FROM research_attempts a JOIN research_replicates r ON r.id=a.replicate JOIN research_experiments e ON e.id=r.experiment WHERE a.id=? AND e.owner=?", (attempt, self.store.owner)).fetchone()
            if not row:
                raise KeyError("Attempt not found")
            if row["state"] != "QUEUED":
                raise RuntimeError("Attempt is already owned by a live worker or is terminal")
            fence = row["fencing"] + 1
            now_s = time.time()
            changed = db.execute("UPDATE research_attempts SET state='LEASED',worker=?,fencing=?,heartbeat=?,lease_expires=? WHERE id=? AND fencing=?",
                                 (worker, fence, now_s, now_s + lease_seconds, attempt, row["fencing"])).rowcount
            if changed != 1:
                raise RuntimeError("Concurrent lease claim")
            return {"attempt_id": attempt, "worker": worker, "fencing": fence, "lease_expires": now_s + lease_seconds}

    def heartbeat(self, attempt, worker, fencing, lease_seconds=30):
        now_s = time.time()
        with self.store.conn() as db:
            db.execute("BEGIN IMMEDIATE")
            changed = db.execute("UPDATE research_attempts SET heartbeat=?,lease_expires=? WHERE id=? AND worker=? AND fencing=? AND state='LEASED' AND lease_expires>?",
                                 (now_s, now_s + lease_seconds, attempt, worker, fencing, now_s)).rowcount
            if changed != 1:
                raise RuntimeError("Stale or expired worker lease")
        return {"heartbeat": now_s, "lease_expires": now_s + lease_seconds}

    def commit_checkpoint(self, attempt, worker, fencing, payload):
        if not isinstance(payload, (bytes, bytearray)) or not payload or len(payload) > 50_000_000:
            raise ValueError("Checkpoint payload must be non-empty bytes under 50 MB")
        digest = hashlib.sha256(payload).hexdigest()
        with self.store.conn() as db:
            db.execute("BEGIN IMMEDIATE")
            owner = db.execute("SELECT owner FROM research_experiments e JOIN research_replicates r ON r.experiment=e.id JOIN research_attempts a ON a.replicate=r.id WHERE a.id=?", (attempt,)).fetchone()
            row = db.execute("SELECT * FROM research_attempts WHERE id=?", (attempt,)).fetchone()
            if not owner or owner["owner"] != self.store.owner or row["state"] != "LEASED" or row["worker"] != worker or row["fencing"] != fencing or row["lease_expires"] <= time.time():
                raise RuntimeError("Stale worker cannot publish checkpoint")
            seq = db.execute("SELECT COALESCE(MAX(sequence),0)+1 FROM research_checkpoints WHERE attempt=?", (attempt,)).fetchone()[0]
            db.execute("INSERT INTO research_checkpoints VALUES (?,?,?,?,?,?)", (attempt, seq, fencing, bytes(payload), digest, now()))
        return {"sequence": seq, "sha256": digest}

    def finish_attempt(self, attempt, worker, fencing, result, resource_usage):
        if not isinstance(result, dict) or not isinstance(resource_usage, dict):
            raise ValueError("Attempt result and measured resource usage are required")
        encoded = canonical(result)
        usage = canonical(resource_usage)
        with self.store.conn() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT a.*,e.owner,r.experiment FROM research_attempts a JOIN research_replicates r ON r.id=a.replicate JOIN research_experiments e ON e.id=r.experiment WHERE a.id=? AND e.owner=?", (attempt, self.store.owner)).fetchone()
            if not row:
                raise KeyError("Attempt not found")
            if row["state"] != "LEASED" or row["worker"] != worker or row["fencing"] != fencing or row["lease_expires"] <= time.time():
                raise RuntimeError("Stale worker cannot commit a result")
            rep = db.execute("SELECT result FROM research_replicates WHERE id=?", (row["replicate"],)).fetchone()
            if rep["result"] is not None:
                raise ValueError("A replicate can contribute at most one terminal observation")
            db.execute("UPDATE research_replicates SET result=?,state='COMPLETED' WHERE id=? AND result IS NULL", (encoded, row["replicate"]))
            db.execute("UPDATE research_attempts SET state='COMPLETED',lease_expires=NULL,heartbeat=?,resource_usage=? WHERE id=? AND fencing=?", (time.time(), usage, attempt, fencing))
            remaining = db.execute("SELECT COUNT(*) FROM research_replicates WHERE experiment=? AND state!='COMPLETED'", (row["experiment"],)).fetchone()[0]
            if remaining == 0:
                db.execute("UPDATE research_experiments SET state='COMPLETED' WHERE id=?", (row["experiment"],))
        return {"attempt_id": attempt, "state": "COMPLETED", "resource_usage": json.loads(usage)}

    def recover_attempt(self, attempt):
        """Fence expired workers; does not resume because optimizer/RNG progress is not established."""
        with self.store.conn() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT a.*,e.owner FROM research_attempts a JOIN research_replicates r ON r.id=a.replicate JOIN research_experiments e ON e.id=r.experiment WHERE a.id=? AND e.owner=?", (attempt, self.store.owner)).fetchone()
            if not row:
                raise KeyError("Attempt not found")
            if row["state"] != "LEASED" or row["lease_expires"] > time.time():
                return {"state": row["state"], "recovered": False}
            checkpoint = db.execute("SELECT * FROM research_checkpoints WHERE attempt=? ORDER BY sequence DESC LIMIT 1", (attempt,)).fetchone()
            valid = checkpoint is not None and hashlib.sha256(checkpoint["payload"]).hexdigest() == checkpoint["sha256"] and checkpoint["fencing"] == row["fencing"]
            state = "NEEDS_REVIEW"
            db.execute("UPDATE research_attempts SET state=?,fencing=fencing+1,worker=NULL,lease_expires=NULL WHERE id=? AND fencing=?", (state, attempt, row["fencing"]))
            return {"state": state, "recovered": True, "checkpoint_verified": bool(valid),
                    "resume_supported": False, "reason": "fenced after lease expiry; checkpoint verification does not establish optimizer, RNG, and progress completeness"}

    def retry_attempt(self, attempt, process_tree_terminated=False):
        if not process_tree_terminated:
            raise RuntimeError("Retry requires verified process-tree termination")
        with self.store.conn() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT a.state,a.replicate,e.owner,r.result FROM research_attempts a JOIN research_replicates r ON r.id=a.replicate JOIN research_experiments e ON e.id=r.experiment WHERE a.id=? AND e.owner=?", (attempt, self.store.owner)).fetchone()
            if not row:
                raise KeyError("Attempt not found")
            if row["state"] != "NEEDS_REVIEW" or row["result"] is not None:
                raise ValueError("Only an unresolved attempt with no replicate result can be retried")
            number = db.execute("SELECT MAX(attempt_no)+1 FROM research_attempts WHERE replicate=?", (row["replicate"],)).fetchone()[0]
            new = uuid4().hex
            db.execute("INSERT INTO research_attempts(id,replicate,attempt_no,state,created) VALUES (?,?,?,'QUEUED',?)", (new, row["replicate"], number, now()))
            return {"attempt_id": new, "replicate_id": row["replicate"], "attempt_no": number, "independent_replicate_added": False}

    def reserve_holdout(self, session, experiment, holdout_key, candidate_sha256, analysis_plan, evaluation_family):
        """Global one-use holdout lock; uniqueness is independent of protocol/family keys."""
        if not isinstance(holdout_key, str) or len(holdout_key) != 64 or not isinstance(candidate_sha256, str) or len(candidate_sha256) != 64:
            raise ValueError("Holdout and candidate must be SHA-256 identities")
        if not isinstance(analysis_plan, dict) or not evaluation_family:
            raise ValueError("Frozen analysis plan and evaluation family are required")
        analysis_encoded = canonical(analysis_plan)
        analysis_sha = hashlib.sha256(analysis_encoded.encode()).hexdigest()
        token = secrets.token_urlsafe(32)
        with self.store.conn() as db:
            db.execute("BEGIN IMMEDIATE")
            self._session(db, session)
            exp = db.execute("SELECT protocol_sha256 FROM research_experiments WHERE id=? AND session=? AND owner=?", (experiment, session, self.store.owner)).fetchone()
            if not exp:
                raise KeyError("Experiment not found")
            evaluation_key = hashlib.sha256(canonical({"holdout_key": holdout_key, "candidate_sha256": candidate_sha256,
                "protocol_sha256": exp["protocol_sha256"], "analysis_sha256": analysis_sha,
                "evaluation_family": evaluation_family}).encode()).hexdigest()
            previous = db.execute("SELECT * FROM research_holdout_reservations WHERE holdout_key=?", (holdout_key,)).fetchone()
            if previous:
                if previous["evaluation_key"] != evaluation_key:
                    raise ValueError("This holdout is already reserved or consumed for a different candidate, protocol, or evaluation family")
                sealed = db.execute("SELECT result,result_sha256 FROM research_sealed_evaluations WHERE holdout=?", (previous["id"],)).fetchone()
                if sealed:
                    if hashlib.sha256(sealed["result"].encode()).hexdigest() != sealed["result_sha256"]:
                        raise ValueError("Sealed evaluation integrity check failed")
                    return {"state": "SEALED", "holdout_id": previous["id"], "evaluation_key": evaluation_key,
                            "result": json.loads(sealed["result"]), "replayed": True}
                return {"state": previous["state"], "holdout_id": previous["id"], "evaluation_key": evaluation_key,
                        "replayed": True, "authorization_reissued": False}
            ident = uuid4().hex
            timestamp = now()
            protocol_sha = exp["protocol_sha256"]
            db.execute("INSERT INTO research_holdout_reservations VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (ident, holdout_key, session, experiment, self.store.owner, candidate_sha256, protocol_sha, analysis_sha,
                 evaluation_family, evaluation_key, hashlib.sha256(token.encode()).hexdigest(), "RESERVED", None, timestamp, timestamp))
            audit = canonical({"evaluation_key": evaluation_key, "candidate_sha256": candidate_sha256, "analysis_sha256": analysis_sha})
            db.execute("INSERT INTO research_test_access_events(holdout,evaluation_key,event,evaluator_pid,at,detail,sha256) VALUES (?,?,?,?,?,?,?)",
                (ident, evaluation_key, "HOLDOUT_RESERVED", None, timestamp, audit, hashlib.sha256(audit.encode()).hexdigest()))
            return {"state": "RESERVED", "holdout_id": ident, "evaluation_key": evaluation_key,
                    "authorization_token": token, "replayed": False}

    def begin_holdout_evaluation(self, session, holdout_id, token, evaluator_pid):
        if type(evaluator_pid) is not int or evaluator_pid < 1 or evaluator_pid == os.getpid():
            raise ValueError("Evaluator must be a separate operating-system process")
        try:
            import psutil
            evaluator = psutil.Process(evaluator_pid)
            if not evaluator.is_running():
                raise ValueError("Evaluator process is not running")
        except (psutil.NoSuchProcess, psutil.AccessDenied) as exc:
            raise ValueError("Evaluator process identity cannot be verified") from exc
        with self.store.conn() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM research_holdout_reservations WHERE id=? AND session=? AND owner=?", (holdout_id, session, self.store.owner)).fetchone()
            if not row:
                raise KeyError("Holdout reservation not found")
            if row["state"] != "RESERVED" or not secrets.compare_digest(row["authorization_sha256"], hashlib.sha256(token.encode()).hexdigest()):
                raise ValueError("Invalid, expired, or already consumed holdout authorization")
            # A live separate PID is identity checking, not a sandbox attestation. No test
            # bytes may be exposed until platform process restrictions are verified.
            changed = db.execute("UPDATE research_holdout_reservations SET state='EVALUATING',evaluator_pid=?,updated=? WHERE id=? AND state='RESERVED'",
                                 (evaluator_pid, now(), holdout_id)).rowcount
            if changed != 1:
                raise RuntimeError("Holdout reservation was concurrently consumed")
            detail = canonical({"pid": evaluator_pid, "authorization_consumed": True})
            db.execute("INSERT INTO research_test_access_events(holdout,evaluation_key,event,evaluator_pid,at,detail,sha256) VALUES (?,?,?,?,?,?,?)",
                (holdout_id, row["evaluation_key"], "EVALUATOR_AUTHORIZED", evaluator_pid, now(), detail, hashlib.sha256(detail.encode()).hexdigest()))
            return {"holdout_id": holdout_id, "evaluation_key": row["evaluation_key"], "state": "EVALUATING"}

    def seal_holdout_evaluation(self, session, holdout_id, evaluator_pid, result):
        encoded = canonical(result)
        digest = hashlib.sha256(encoded.encode()).hexdigest()
        with self.store.conn() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM research_holdout_reservations WHERE id=? AND session=? AND owner=?", (holdout_id, session, self.store.owner)).fetchone()
            if not row:
                raise KeyError("Holdout reservation not found")
            if row["state"] != "EVALUATING" or row["evaluator_pid"] != evaluator_pid:
                raise ValueError("Evaluator identity does not own this holdout reservation")
            db.execute("INSERT INTO research_sealed_evaluations VALUES (?,?,?, ?,?)", (holdout_id, row["evaluation_key"], encoded, digest, now()))
            db.execute("UPDATE research_holdout_reservations SET state='SEALED',updated=? WHERE id=? AND state='EVALUATING'", (now(), holdout_id))
            detail = canonical({"pid": evaluator_pid, "result_sha256": digest})
            db.execute("INSERT INTO research_test_access_events(holdout,evaluation_key,event,evaluator_pid,at,detail,sha256) VALUES (?,?,?,?,?,?,?)",
                (holdout_id, row["evaluation_key"], "EVALUATION_SEALED", evaluator_pid, now(), detail, hashlib.sha256(detail.encode()).hexdigest()))
        return {"holdout_id": holdout_id, "evaluation_key": row["evaluation_key"], "result_sha256": digest, "state": "SEALED"}
