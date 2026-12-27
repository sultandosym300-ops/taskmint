"""Phase 5 session and evidence persistence schema; loaded by Store.setup()."""

PHASE5_SCHEMA = """
CREATE TABLE IF NOT EXISTS research_sessions (
 id TEXT PRIMARY KEY,
 owner TEXT NOT NULL REFERENCES users(id),
 goal TEXT NOT NULL,
 mode TEXT NOT NULL CHECK (mode IN ('ASSISTED','SUPERVISED_AUTONOMY','BOUNDED_AUTONOMY')),
 state TEXT NOT NULL CHECK (state IN ('CREATED','PLANNING','READY','RUNNING','CANCELLING','ANALYZING','VALIDATING','NEEDS_REVIEW','COMPLETED','CANCELLED','STOPPED','FAILED')),
 constraints TEXT NOT NULL,
 budget_limit TEXT NOT NULL,
 budget_reserved TEXT NOT NULL DEFAULT '{}',
 budget_consumed TEXT NOT NULL DEFAULT '{}',
 budget_overrun INTEGER NOT NULL DEFAULT 0 CHECK (budget_overrun IN (0,1)),
 state_version INTEGER NOT NULL DEFAULT 0,
 created TEXT NOT NULL,
 updated TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS research_session_owner ON research_sessions(owner,created);
CREATE TABLE IF NOT EXISTS research_session_events (
 seq INTEGER PRIMARY KEY,
 session TEXT NOT NULL REFERENCES research_sessions(id),
 event_id TEXT NOT NULL,
 at TEXT NOT NULL,
 from_state TEXT,
 to_state TEXT,
 actor TEXT NOT NULL,
 payload TEXT NOT NULL,
 sha256 TEXT NOT NULL,
 UNIQUE(session,event_id)
);
CREATE INDEX IF NOT EXISTS research_session_event_order ON research_session_events(session,seq);
CREATE TRIGGER IF NOT EXISTS research_session_events_no_update BEFORE UPDATE ON research_session_events
BEGIN SELECT RAISE(ABORT, 'research session events are immutable'); END;
CREATE TRIGGER IF NOT EXISTS research_session_events_no_delete BEFORE DELETE ON research_session_events
BEGIN SELECT RAISE(ABORT, 'research session events are immutable'); END;
CREATE TABLE IF NOT EXISTS research_hypotheses (
 id TEXT NOT NULL, session TEXT NOT NULL REFERENCES research_sessions(id), owner TEXT NOT NULL REFERENCES users(id),
 version INTEGER NOT NULL, status TEXT NOT NULL CHECK(status IN ('DRAFT','PROPOSED','APPROVED','TESTING','SUPPORTED','REJECTED','INCONCLUSIVE','CONFLICTING_EVIDENCE','ABANDONED')),
 payload TEXT NOT NULL, sha256 TEXT NOT NULL, supersedes TEXT REFERENCES research_hypotheses(id), created TEXT NOT NULL,
 PRIMARY KEY(id), UNIQUE(session,version)
);
CREATE TRIGGER IF NOT EXISTS research_hypotheses_no_update BEFORE UPDATE ON research_hypotheses
BEGIN SELECT RAISE(ABORT, 'hypothesis versions are immutable'); END;
CREATE TRIGGER IF NOT EXISTS research_hypotheses_no_delete BEFORE DELETE ON research_hypotheses
BEGIN SELECT RAISE(ABORT, 'hypothesis versions are immutable'); END;
CREATE TABLE IF NOT EXISTS research_hypothesis_events (
 seq INTEGER PRIMARY KEY, hypothesis TEXT NOT NULL REFERENCES research_hypotheses(id), status TEXT NOT NULL,
 actor TEXT NOT NULL, evidence TEXT NOT NULL, at TEXT NOT NULL, sha256 TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS research_hypothesis_events_no_update BEFORE UPDATE ON research_hypothesis_events
BEGIN SELECT RAISE(ABORT, 'hypothesis status events are immutable'); END;
CREATE TRIGGER IF NOT EXISTS research_hypothesis_events_no_delete BEFORE DELETE ON research_hypothesis_events
BEGIN SELECT RAISE(ABORT, 'hypothesis status events are immutable'); END;
CREATE TABLE IF NOT EXISTS research_experiments (
 id TEXT PRIMARY KEY, session TEXT NOT NULL REFERENCES research_sessions(id), owner TEXT NOT NULL REFERENCES users(id),
 hypothesis TEXT REFERENCES research_hypotheses(id), experiment_key TEXT NOT NULL, protocol TEXT NOT NULL, protocol_sha256 TEXT NOT NULL,
 state TEXT NOT NULL, created TEXT NOT NULL, UNIQUE(session,experiment_key)
);
CREATE TABLE IF NOT EXISTS research_source_snapshots (
 id TEXT PRIMARY KEY, session TEXT NOT NULL REFERENCES research_sessions(id), owner TEXT NOT NULL REFERENCES users(id),
 manifest TEXT NOT NULL, sha256 TEXT NOT NULL, payload BLOB NOT NULL, created TEXT NOT NULL, UNIQUE(session,sha256)
);
CREATE TRIGGER IF NOT EXISTS research_source_snapshots_no_update BEFORE UPDATE ON research_source_snapshots
BEGIN SELECT RAISE(ABORT, 'source snapshots are immutable'); END;
CREATE TRIGGER IF NOT EXISTS research_source_snapshots_no_delete BEFORE DELETE ON research_source_snapshots
BEGIN SELECT RAISE(ABORT, 'source snapshots are immutable'); END;
CREATE TABLE IF NOT EXISTS research_replicates (
 id TEXT PRIMARY KEY, experiment TEXT NOT NULL REFERENCES research_experiments(id), replicate_key TEXT NOT NULL,
 seed INTEGER NOT NULL, state TEXT NOT NULL DEFAULT 'QUEUED', result TEXT, UNIQUE(experiment,replicate_key)
);
CREATE TABLE IF NOT EXISTS research_attempts (
 id TEXT PRIMARY KEY, replicate TEXT NOT NULL REFERENCES research_replicates(id), attempt_no INTEGER NOT NULL,
 state TEXT NOT NULL, worker TEXT, fencing INTEGER NOT NULL DEFAULT 0, lease_expires REAL, heartbeat REAL,
 cancel_requested INTEGER NOT NULL DEFAULT 0, resource_usage TEXT NOT NULL DEFAULT '{}', created TEXT NOT NULL, UNIQUE(replicate,attempt_no)
);
CREATE TABLE IF NOT EXISTS research_checkpoints (
 attempt TEXT NOT NULL REFERENCES research_attempts(id), sequence INTEGER NOT NULL, fencing INTEGER NOT NULL,
 payload BLOB NOT NULL, sha256 TEXT NOT NULL, created TEXT NOT NULL, PRIMARY KEY(attempt,sequence)
);
CREATE TRIGGER IF NOT EXISTS research_checkpoints_no_update BEFORE UPDATE ON research_checkpoints
BEGIN SELECT RAISE(ABORT, 'research checkpoints are immutable'); END;
CREATE TRIGGER IF NOT EXISTS research_checkpoints_no_delete BEFORE DELETE ON research_checkpoints
BEGIN SELECT RAISE(ABORT, 'research checkpoints are immutable'); END;
CREATE TABLE IF NOT EXISTS research_budget_reservations (
 id TEXT PRIMARY KEY, session TEXT NOT NULL REFERENCES research_sessions(id), experiment TEXT REFERENCES research_experiments(id),
 idempotency_key TEXT NOT NULL, reserved TEXT NOT NULL, consumed TEXT NOT NULL DEFAULT '{}', state TEXT NOT NULL,
 created TEXT NOT NULL, updated TEXT NOT NULL, UNIQUE(session,idempotency_key)
);
CREATE TABLE IF NOT EXISTS research_evidence (
 id TEXT PRIMARY KEY, session TEXT NOT NULL REFERENCES research_sessions(id), owner TEXT NOT NULL REFERENCES users(id),
 kind TEXT NOT NULL CHECK(kind IN ('DIRECT_OBSERVATION','STATISTICAL_RESULT','REPRODUCIBILITY_RESULT','INTERPRETATION','EXTERNAL_EVIDENCE','UNVERIFIED_CLAIM')),
 payload TEXT NOT NULL, sha256 TEXT NOT NULL, created TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS research_holdout_reservations (
 id TEXT PRIMARY KEY, holdout_key TEXT NOT NULL UNIQUE, session TEXT NOT NULL REFERENCES research_sessions(id),
 experiment TEXT NOT NULL REFERENCES research_experiments(id), owner TEXT NOT NULL REFERENCES users(id),
 candidate_sha256 TEXT NOT NULL, protocol_sha256 TEXT NOT NULL, analysis_sha256 TEXT NOT NULL, evaluation_family TEXT NOT NULL,
 evaluation_key TEXT NOT NULL UNIQUE, authorization_sha256 TEXT NOT NULL, state TEXT NOT NULL CHECK(state IN ('RESERVED','EVALUATING','SEALED','QUARANTINED')),
 evaluator_pid INTEGER, created TEXT NOT NULL, updated TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS research_sealed_evaluations (
 holdout TEXT PRIMARY KEY REFERENCES research_holdout_reservations(id), evaluation_key TEXT NOT NULL UNIQUE,
 result TEXT NOT NULL, result_sha256 TEXT NOT NULL, sealed_at TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS research_sealed_evaluations_no_update BEFORE UPDATE ON research_sealed_evaluations
BEGIN SELECT RAISE(ABORT, 'sealed test evaluations are immutable'); END;
CREATE TRIGGER IF NOT EXISTS research_sealed_evaluations_no_delete BEFORE DELETE ON research_sealed_evaluations
BEGIN SELECT RAISE(ABORT, 'sealed test evaluations are immutable'); END;
CREATE TABLE IF NOT EXISTS research_test_access_events (
 seq INTEGER PRIMARY KEY, holdout TEXT NOT NULL REFERENCES research_holdout_reservations(id), evaluation_key TEXT NOT NULL,
 event TEXT NOT NULL, evaluator_pid INTEGER, at TEXT NOT NULL, detail TEXT NOT NULL, sha256 TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS research_test_access_events_no_update BEFORE UPDATE ON research_test_access_events
BEGIN SELECT RAISE(ABORT, 'test access events are immutable'); END;
CREATE TRIGGER IF NOT EXISTS research_test_access_events_no_delete BEFORE DELETE ON research_test_access_events
BEGIN SELECT RAISE(ABORT, 'test access events are immutable'); END;
CREATE TRIGGER IF NOT EXISTS research_evidence_no_update BEFORE UPDATE ON research_evidence
BEGIN SELECT RAISE(ABORT, 'evidence records are immutable'); END;
CREATE TRIGGER IF NOT EXISTS research_evidence_no_delete BEFORE DELETE ON research_evidence
BEGIN SELECT RAISE(ABORT, 'evidence records are immutable'); END;
"""
