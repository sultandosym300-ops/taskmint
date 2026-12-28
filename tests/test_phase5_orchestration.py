from concurrent.futures import ThreadPoolExecutor
import hashlib
import subprocess
import sys

import pytest

from backend.store import Store
from research.orchestrator import Orchestrator
from research.session import InvalidTransition, SessionRepository
from research.reproducibility import classify_replay
from research.reproducibility import capture_source_snapshot


def setup_store(path, limits=None):
    store = Store(path, owner="owner")
    store.setup()
    with store.conn() as db:
        db.execute("INSERT INTO users(id,email,password,created) VALUES ('owner','owner@example.test','x','now')")
    limits = limits or {"max_experiments": 1, "max_trials": 5, "cpu_seconds": 100., "wall_seconds": 100., "memory_bytes": 100000000, "max_concurrent_jobs": 1}
    session = SessionRepository(store).create("Compare a frozen candidate and baseline", budget=limits)
    return store, session["id"]


def test_hypothesis_versions_immutable_and_gaps_reference_records(tmp_path):
    store, sid = setup_store(tmp_path / "research.db")
    repo = Orchestrator(store)
    h = repo.add_hypothesis(sid, "Optuna reduces loss", "optimizer", "log_loss", "TaskMint cold", "lower", .02)
    assert h["version"] == 1
    newer = repo.add_hypothesis(sid, "Optuna reduces log loss by at least 0.02", "optimizer", "log_loss", "TaskMint cold", "lower", .02, supersedes=h["id"])
    assert newer["version"] == 2
    with store.conn() as db, pytest.raises(Exception):
        db.execute("UPDATE research_hypotheses SET status='APPROVED' WHERE id=?", (h["id"],))


def test_atomic_budget_admission_has_one_winner_under_concurrent_requests(tmp_path):
    store, sid = setup_store(tmp_path / "research.db")
    amount = {"max_experiments": 1, "max_trials": 5, "cpu_seconds": 100., "wall_seconds": 100., "memory_bytes": 100000000, "max_concurrent_jobs": 1}
    def reserve(key):
        try:
            return Orchestrator(store).reserve(sid, amount, key)["state"]
        except ValueError:
            return "REJECTED"
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(reserve, ["one", "two"]))
    assert results.count("RESERVED") == 1
    assert results.count("REJECTED") == 1


def test_actual_budget_overrun_is_recorded_and_requires_review(tmp_path):
    store, sid = setup_store(tmp_path / "research.db")
    repo = Orchestrator(store)
    reservation = repo.reserve(sid, {"max_experiments": 1, "max_trials": 1, "cpu_seconds": 2., "wall_seconds": 2., "memory_bytes": 1000, "max_concurrent_jobs": 1}, "run")
    result = repo.reconcile(sid, reservation["id"], {"max_experiments": 1, "max_trials": 1, "cpu_seconds": 3., "wall_seconds": 2., "memory_bytes": 1000, "max_concurrent_jobs": 1})
    assert result["overrun"] is True
    assert SessionRepository(store).get(sid)["state"] == "NEEDS_REVIEW"
    with pytest.raises(ValueError, match="budget overrun"):
        repo.reserve(sid, {"max_experiments": 1, "max_trials": 1, "cpu_seconds": 1., "wall_seconds": 1., "memory_bytes": 1000, "max_concurrent_jobs": 1}, "after-overrun")


def test_running_budget_reservation_cannot_be_released_by_caller_boolean(tmp_path):
    store, sid = setup_store(tmp_path / 'budget-release.db')
    repo = Orchestrator(store)
    reservation = repo.reserve(sid, {"max_experiments": 1, "max_trials": 1, "cpu_seconds": 2., "wall_seconds": 2., "memory_bytes": 1000, "max_concurrent_jobs": 1}, "run")
    with store.conn() as db:
        db.execute("UPDATE research_budget_reservations SET state='RUNNING' WHERE id=?", (reservation['id'],))
    with pytest.raises(RuntimeError, match='supervisor termination receipt'):
        repo.release_reservation(sid, reservation['id'], 'caller claims stopped', worker_terminated=True)
    with store.conn() as db:
        assert db.execute("SELECT state FROM research_budget_reservations WHERE id=?", (reservation['id'],)).fetchone()['state'] == 'RUNNING'


def test_stale_worker_is_fenced_and_checkpoint_is_verified(tmp_path):
    store, sid = setup_store(tmp_path / "research.db")
    repo = Orchestrator(store)
    with store.conn() as db:
        db.execute("INSERT INTO research_experiments VALUES ('e',?,'owner',NULL,'key','{}','hash','RUNNING','now')", (sid,))
        db.execute("INSERT INTO research_replicates(id,experiment,replicate_key,seed) VALUES ('r','e','rep',1)")
        db.execute("INSERT INTO research_attempts(id,replicate,attempt_no,state,created) VALUES ('a','r',1,'QUEUED','now')")
    lease = repo.claim_attempt("a", "worker-a", 1)
    saved = repo.commit_checkpoint("a", "worker-a", lease["fencing"], b"verified bytes")
    assert saved["sequence"] == 1
    with store.conn() as db:
        db.execute("UPDATE research_attempts SET lease_expires=0 WHERE id='a'")
    recovered = repo.recover_attempt("a")
    assert recovered["state"] == "QUARANTINED"
    assert recovered["checkpoint_verified"] is True
    assert recovered["resume_supported"] is False
    with pytest.raises(RuntimeError):
        repo.commit_checkpoint("a", "worker-a", lease["fencing"], b"stale")
    with pytest.raises(RuntimeError):
        repo.retry_attempt("a")
    with pytest.raises(RuntimeError, match="supervisor"):
        repo.retry_attempt("a", process_tree_terminated=True)
    with store.conn() as db:
        db.execute("UPDATE research_sessions SET state='CANCELLING' WHERE id=?", (sid,))
    with pytest.raises(InvalidTransition, match="worker remains leased"):
        SessionRepository(store).transition(sid, "CANCELLING", "CANCELLED", {"reason": "still quarantined"})


def test_replay_classification_refuses_changed_or_missing_inputs():
    original = {"source_sha256": "s", "dataset_sha256": "d", "dependencies_sha256": "p", "result_sha256": "r", "metric": .2}
    assert classify_replay(original, original)["classification"] == "EXACT_REPRODUCTION"
    changed = original | {"dataset_sha256": "different"}
    assert classify_replay(original, changed)["classification"] == "NOT_REPRODUCIBLE"
    assert classify_replay(original, original, source_available=False)["classification"] == "NOT_REPRODUCIBLE"


def test_dirty_source_snapshot_contains_reconstructable_bytes(tmp_path):
    import subprocess
    root = tmp_path / "source"
    root.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.test"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=root, check=True)
    (root / "tracked.py").write_text("base = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "tracked.py"], cwd=root, check=True)
    subprocess.run(["git", "commit", "-qm", "base"], cwd=root, check=True)
    (root / "tracked.py").write_text("base = 2\n", encoding="utf-8")
    (root / "new.py").write_text("new = True\n", encoding="utf-8")
    (root / "removed.py").write_text("removed = True\n", encoding="utf-8")
    subprocess.run(["git", "add", "removed.py"], cwd=root, check=True)
    subprocess.run(["git", "commit", "-qm", "add removable"], cwd=root, check=True)
    (root / "removed.py").unlink()
    payload, manifest = capture_source_snapshot(root)
    assert manifest["reconstructable"] is True
    assert manifest["snapshot_bytes"] == len(payload)
    assert manifest["files"] == ["new.py", "tracked.py"]
    assert manifest["deleted_files"] == ["removed.py"]


def test_holdout_identity_is_global_and_unintegrated_evaluator_fails_closed(tmp_path):
    store, sid = setup_store(tmp_path / "research.db")
    repo = Orchestrator(store)
    with store.conn() as db:
        db.execute("INSERT INTO research_experiments VALUES ('e',?,'owner',NULL,'key','{}',?,'READY','now')", (sid, "a" * 64))
    reserved = repo.reserve_holdout(sid, "e", "b" * 64, "c" * 64, {"template": "paired_continuous_t_v1"}, "family-1")
    duplicate = repo.reserve_holdout(sid, "e", "b" * 64, "c" * 64, {"template": "paired_continuous_t_v1"}, "family-1")
    assert duplicate["replayed"] is True
    assert duplicate["authorization_reissued"] is False
    with pytest.raises(ValueError):
        repo.reserve_holdout(sid, "e", "b" * 64, "d" * 64, {"template": "paired_continuous_t_v1"}, "family-2")
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(20)"])
    try:
        with pytest.raises(RuntimeError, match="isolated evaluator"):
            repo.begin_holdout_evaluation(sid, reserved["holdout_id"], reserved["authorization_token"], child.pid)
        with pytest.raises(RuntimeError, match="isolated evaluator"):
            repo.seal_holdout_evaluation(sid, reserved["holdout_id"], child.pid, {"metric": .4})
    finally:
        child.terminate()
        child.wait(timeout=5)
    assert duplicate["state"] == "RESERVED"


def test_sealed_holdout_result_is_not_returned_to_another_owner_or_session(tmp_path):
    path = tmp_path / 'research.db'
    store, sid = setup_store(path)
    repo = Orchestrator(store)
    with store.conn() as db:
        db.execute("INSERT INTO research_experiments VALUES ('e',?,'owner',NULL,'key','{}',?,'READY','now')", (sid, 'a' * 64))
    reserved = repo.reserve_holdout(sid, 'e', 'b' * 64, 'c' * 64,
                                    {'template': 'paired_continuous_t_v1'}, 'family-1')
    sealed_result = '{"metric":0.4}'
    with store.conn() as db:
        db.execute("UPDATE research_holdout_reservations SET state='SEALED' WHERE id=?", (reserved['holdout_id'],))
        db.execute("INSERT INTO research_sealed_evaluations VALUES (?,?,?,?,?)",
                   (reserved['holdout_id'], reserved['evaluation_key'], sealed_result,
                    hashlib.sha256(sealed_result.encode()).hexdigest(), 'now'))
    same_owner_retry = repo.reserve_holdout(sid, 'e', 'b' * 64, 'c' * 64,
                                            {'template': 'paired_continuous_t_v1'}, 'family-1')
    assert same_owner_retry['result'] == {'metric': 0.4}
    assert same_owner_retry['replayed'] is True

    other = Store(path, owner='owner-b')
    other.setup()
    with other.conn() as db:
        db.execute("INSERT INTO users(id,email,password,created) VALUES ('owner-b','owner-b@example.test','x','now')")
    other_session = SessionRepository(other).create('A different owner session')['id']
    with other.conn() as db:
        db.execute("INSERT INTO research_experiments VALUES ('e2',?,'owner-b',NULL,'key','{}',?,'READY','now')", (other_session, 'a' * 64))
    with pytest.raises((KeyError, ValueError)):
        Orchestrator(other).reserve_holdout(other_session, 'e2', 'b' * 64, 'c' * 64,
                                            {'template': 'paired_continuous_t_v1'}, 'family-1')


def test_cancel_request_wins_over_a_later_attempt_result_commit(tmp_path):
    store, sid = setup_store(tmp_path / 'cancel-race.db')
    repo = Orchestrator(store)
    sessions = SessionRepository(store)
    with store.conn() as db:
        db.execute("UPDATE research_sessions SET state='RUNNING' WHERE id=?", (sid,))
        db.execute("INSERT INTO research_experiments VALUES ('e',?,'owner',NULL,'key','{}','hash','RUNNING','now')", (sid,))
        db.execute("INSERT INTO research_replicates(id,experiment,replicate_key,seed) VALUES ('r','e','rep',1)")
        db.execute("INSERT INTO research_attempts(id,replicate,attempt_no,state,created) VALUES ('a','r',1,'QUEUED','now')")
    lease = repo.claim_attempt('a', 'worker-a', 30)
    sessions.transition(sid, 'RUNNING', 'CANCELLING', {'reason': 'user request'}, event_id='cancel-race')
    with pytest.raises(RuntimeError, match='cancel'):
        repo.finish_attempt('a', 'worker-a', lease['fencing'], {'value': 1.}, {'cpu_seconds': .1})
    with store.conn() as db:
        assert db.execute("SELECT result FROM research_replicates WHERE id='r'").fetchone()['result'] is None


def test_interpretation_evidence_cannot_authorize_a_supported_hypothesis(tmp_path):
    store, sid = setup_store(tmp_path / 'forged-status.db')
    repo = Orchestrator(store)
    hypothesis = repo.add_hypothesis(sid, 'Candidate improves metric', 'method', 'score', 'baseline', 'higher', .1)
    with store.conn() as db:
        db.execute("INSERT INTO research_experiments VALUES ('completed-exp',?,'owner',?,'key','{}','hash','COMPLETED','now')",
                   (sid, hypothesis['id']))
    repo.transition_hypothesis(hypothesis['id'], 'PROPOSED')
    repo.transition_hypothesis(hypothesis['id'], 'APPROVED')
    repo.transition_hypothesis(hypothesis['id'], 'TESTING')
    evidence = repo.add_evidence(sid, 'INTERPRETATION', {
        'analysis_status': 'ANALYZED', 'hypothesis_status': 'SUPPORTED',
        'independent_unit_count': 100, 'power': 1., 'source': 'caller supplied'})
    with pytest.raises(ValueError, match='statistical'):
        repo.transition_hypothesis(hypothesis['id'], 'SUPPORTED', {'evidence_id': evidence['id']})
