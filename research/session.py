"""Research session state machine and owner-scoped transactional repository."""
from __future__ import annotations

import hashlib
import json
import math
from uuid import uuid4

from backend.store import now

STATES = {"CREATED", "PLANNING", "READY", "RUNNING", "CANCELLING", "ANALYZING", "VALIDATING", "NEEDS_REVIEW", "COMPLETED", "CANCELLED", "STOPPED", "FAILED"}
MODES = {"ASSISTED", "SUPERVISED_AUTONOMY", "BOUNDED_AUTONOMY"}
TRANSITIONS = {
    "CREATED": {"PLANNING", "STOPPED", "CANCELLED", "FAILED"},
    "PLANNING": {"READY", "NEEDS_REVIEW", "STOPPED", "CANCELLED", "FAILED"},
    "READY": {"RUNNING", "NEEDS_REVIEW", "STOPPED", "CANCELLED", "FAILED"},
    "RUNNING": {"CANCELLING", "ANALYZING", "NEEDS_REVIEW", "FAILED"},
    "CANCELLING": {"CANCELLED", "NEEDS_REVIEW", "FAILED"},
    "ANALYZING": {"VALIDATING", "NEEDS_REVIEW", "CANCELLING", "FAILED"},
    "VALIDATING": {"COMPLETED", "NEEDS_REVIEW", "CANCELLING", "FAILED"},
    "NEEDS_REVIEW": {"PLANNING", "READY", "CANCELLING", "STOPPED", "CANCELLED", "FAILED"},
    "COMPLETED": set(), "CANCELLED": set(), "STOPPED": set(), "FAILED": set(),
}
DEFAULT_BUDGET = {"max_experiments": 8, "max_trials": 32, "cpu_seconds": 600.,
                  "wall_seconds": 900., "memory_bytes": 2_000_000_000, "max_concurrent_jobs": 1}


class InvalidTransition(ValueError):
    pass


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def validate_budget(value):
    if not isinstance(value, dict) or set(value) != set(DEFAULT_BUDGET):
        raise ValueError("Budget must specify exactly max_experiments, max_trials, cpu_seconds, wall_seconds, memory_bytes, and max_concurrent_jobs")
    result = dict(value)
    for key in ("max_experiments", "max_trials", "memory_bytes", "max_concurrent_jobs"):
        if type(result[key]) is not int or result[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("cpu_seconds", "wall_seconds"):
        if isinstance(result[key], bool) or not isinstance(result[key], (int, float)) or not math.isfinite(result[key]) or result[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
        result[key] = float(result[key])
    if result["max_experiments"] > 100 or result["max_trials"] > 1200 or result["max_concurrent_jobs"] > 4:
        raise ValueError("Session budget exceeds the supported hard limit")
    return result


class SessionRepository:
    def __init__(self, store):
        self.store = store

    def create(self, goal, constraints=None, budget=None, mode="ASSISTED", event_id=None):
        owner = self.store.owner
        if not owner:
            raise PermissionError("A signed-in owner is required")
        if not isinstance(goal, str) or not goal.strip() or len(goal.strip()) > 2000:
            raise ValueError("Research goal must contain 1 to 2000 characters")
        if mode not in MODES:
            raise ValueError("Unsupported autonomy mode")
        constraints = constraints or {}
        if not isinstance(constraints, dict):
            raise ValueError("Session constraints must be an object")
        budget = validate_budget(budget if budget is not None else dict(DEFAULT_BUDGET))
        ident, timestamp, event_id = uuid4().hex, now(), event_id or uuid4().hex
        payload = {"goal": goal.strip(), "mode": mode, "constraints": constraints, "budget": budget}
        encoded = canonical(payload)
        digest = hashlib.sha256(encoded.encode()).hexdigest()
        with self.store.conn() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("INSERT INTO research_sessions(id,owner,goal,mode,state,constraints,budget_limit,created,updated) VALUES (?,?,?,?,?,?,?,?,?)",
                       (ident, owner, goal.strip(), mode, "CREATED", canonical(constraints), canonical(budget), timestamp, timestamp))
            db.execute("INSERT INTO research_session_events(session,event_id,at,from_state,to_state,actor,payload,sha256) VALUES (?,?,?,?,?,?,?,?)",
                       (ident, event_id, timestamp, None, "CREATED", owner, encoded, digest))
        return self.get(ident)

    def get(self, ident):
        with self.store.conn() as db:
            row = db.execute("SELECT * FROM research_sessions WHERE id=? AND owner=?", (ident, self.store.owner)).fetchone()
        if row is None:
            raise KeyError("Research session not found")
        value = dict(row)
        for key in ("constraints", "budget_limit", "budget_reserved", "budget_consumed"):
            value[key] = json.loads(value[key])
        value["budget_overrun"] = bool(value["budget_overrun"])
        return value

    def list(self):
        with self.store.conn() as db:
            ids = [r[0] for r in db.execute("SELECT id FROM research_sessions WHERE owner=? ORDER BY created DESC LIMIT 100", (self.store.owner,))]
        return [self.get(ident) for ident in ids]

    def events(self, ident):
        self.get(ident)
        with self.store.conn() as db:
            rows = db.execute("SELECT * FROM research_session_events WHERE session=? ORDER BY seq", (ident,)).fetchall()
        result = []
        for row in rows:
            digest = hashlib.sha256(row["payload"].encode()).hexdigest()
            if digest != row["sha256"]:
                raise ValueError("Research session event hash mismatch")
            result.append(dict(row) | {"payload": json.loads(row["payload"])})
        return result

    def transition(self, ident, expected, target, payload, event_id=None, actor=None):
        if expected not in STATES or target not in STATES:
            raise InvalidTransition("Unknown session state")
        if target not in TRANSITIONS[expected]:
            raise InvalidTransition(f"Illegal research session transition {expected} -> {target}")
        if not isinstance(payload, dict):
            raise ValueError("Transition payload must be an object")
        event_id = event_id or uuid4().hex
        actor = actor or self.store.owner or "system"
        encoded = canonical(payload)
        digest = hashlib.sha256(encoded.encode()).hexdigest()
        replayed = False
        with self.store.conn() as db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute("SELECT * FROM research_session_events WHERE session=? AND event_id=?", (ident, event_id)).fetchone()
            if existing is not None:
                if (existing["from_state"], existing["to_state"], existing["payload"], existing["actor"]) != (expected, target, encoded, actor):
                    raise ValueError("Idempotency event key was reused with different content")
                replayed = True
            else:
                row = db.execute("SELECT state,state_version FROM research_sessions WHERE id=? AND owner=?", (ident, self.store.owner)).fetchone()
                if row is None:
                    raise KeyError("Research session not found")
                if row["state"] != expected:
                    raise InvalidTransition(f"Session state changed: expected {expected}, found {row['state']}")
                if target == "RUNNING":
                    raise InvalidTransition("Phase 5 dispatch is disabled until the separate sealed holdout evaluator and process enforcement pass acceptance")
                if target in {"ANALYZING", "VALIDATING"}:
                    incomplete = db.execute("SELECT COUNT(*) FROM research_experiments WHERE session=? AND owner=? AND state!='COMPLETED'", (ident, self.store.owner)).fetchone()[0]
                    if incomplete:
                        raise InvalidTransition("All scheduled experiments must complete before analysis")
                if target == "VALIDATING":
                    has_analysis = db.execute("SELECT 1 FROM research_evidence WHERE session=? AND owner=? AND kind='STATISTICAL_RESULT' LIMIT 1", (ident, self.store.owner)).fetchone()
                    if not has_analysis:
                        raise InvalidTransition("Validation requires saved preregistered statistical evidence")
                if target == "COMPLETED":
                    has_evidence = db.execute("SELECT 1 FROM research_evidence WHERE session=? AND owner=? LIMIT 1", (ident, self.store.owner)).fetchone()
                    if not has_evidence:
                        raise InvalidTransition("A session cannot complete without persisted evidence")
                if target == "CANCELLING":
                    db.execute("UPDATE research_attempts SET cancel_requested=1 WHERE replicate IN (SELECT r.id FROM research_replicates r JOIN research_experiments e ON e.id=r.experiment WHERE e.session=? AND e.owner=?) AND state IN ('QUEUED','LEASED')", (ident, self.store.owner))
                    db.execute("UPDATE research_attempts SET state='CANCELLED' WHERE replicate IN (SELECT r.id FROM research_replicates r JOIN research_experiments e ON e.id=r.experiment WHERE e.session=? AND e.owner=?) AND state='QUEUED'", (ident, self.store.owner))
                if target in {"STOPPED", "CANCELLED", "FAILED"}:
                    active_attempt = db.execute("SELECT 1 FROM research_attempts a JOIN research_replicates r ON r.id=a.replicate JOIN research_experiments e ON e.id=r.experiment WHERE e.session=? AND e.owner=? AND a.state IN ('LEASED','QUARANTINED') LIMIT 1", (ident, self.store.owner)).fetchone()
                    if active_attempt:
                        raise InvalidTransition("A worker remains leased; cancellation cannot finish before verified process termination")
                    running_reservation = db.execute("SELECT 1 FROM research_budget_reservations WHERE session=? AND state='RUNNING' LIMIT 1", (ident,)).fetchone()
                    if running_reservation:
                        raise InvalidTransition("A running reservation remains held until worker termination is acknowledged")
                    db.execute("UPDATE research_budget_reservations SET state='RELEASED',updated=? WHERE session=? AND state='RESERVED'", (now(), ident))
                    db.execute("UPDATE research_sessions SET budget_reserved='{}' WHERE id=?", (ident,))
                changed = db.execute("UPDATE research_sessions SET state=?,state_version=state_version+1,updated=? WHERE id=? AND owner=? AND state=? AND state_version=?",
                                     (target, now(), ident, self.store.owner, expected, row["state_version"])).rowcount
                if changed != 1:
                    raise InvalidTransition("Concurrent session state change")
                db.execute("INSERT INTO research_session_events(session,event_id,at,from_state,to_state,actor,payload,sha256) VALUES (?,?,?,?,?,?,?,?)",
                           (ident, event_id, now(), expected, target, actor, encoded, digest))
        return self.get(ident)
