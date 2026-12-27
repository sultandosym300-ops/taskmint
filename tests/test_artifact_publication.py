"""Process-level atomicity and idempotency checks for model publication."""
import hashlib
import json
import multiprocessing
from uuid import uuid4

import pytest

from backend.autonomy import AutonomyJobs, publish_versions
from backend.store import Store, now


def _seed_job(path, ident):
    store = Store(path)
    store.setup()
    at = now()
    with store.conn() as db:
        db.execute('INSERT INTO users(id,email,password,created) VALUES (?,?,?,?)',
                   ('owner', f'{ident}@example.test', 'not-used', at))
        db.execute('INSERT INTO research_runs VALUES (?,?,?,?,?,?,?,?,?)',
                   (ident, 'owner', 'running', '{"protocol":"autonomy"}', '[]', None, None, at, at))


def _blobs(candidate=b'candidate-v1'):
    return [
        {'role': 'original', 'format': 'json', 'filename': 'original.json', 'payload': b'baseline-v1'},
        {'role': 'candidate', 'format': 'json', 'filename': 'candidate.json', 'payload': candidate},
    ]


def _publish_child(path, ident, barrier, queue, candidate):
    barrier.wait(timeout=10)
    try:
        publish_versions(Store(path), ident, 'owner', _blobs(candidate), {})
        queue.put('published')
    except Exception as exc:  # send simple, process-safe result to parent
        queue.put(f'{type(exc).__name__}:{exc}')


def _rows(store, ident):
    with store.conn() as db:
        return [dict(row) for row in db.execute(
            'SELECT role,filename,payload,sha FROM autonomy_versions WHERE run=? ORDER BY role', (ident,))]


def test_concurrent_processes_publish_same_candidate_idempotently(tmp_path):
    path = str(tmp_path / 'concurrent.sqlite3')
    ident = uuid4().hex
    _seed_job(path, ident)
    context = multiprocessing.get_context('spawn')
    barrier, queue = context.Barrier(2), context.Queue()
    processes = [context.Process(target=_publish_child,
                                 args=(path, ident, barrier, queue, b'candidate-v1')) for _ in range(2)]
    for process in processes:
        process.start()
    outcomes = [queue.get(timeout=20) for _ in processes]
    for process in processes:
        process.join(timeout=20)
        assert process.exitcode == 0
    assert outcomes == ['published', 'published'] or outcomes == ['published', 'published']
    rows = _rows(Store(path), ident)
    assert [row['role'] for row in rows] == ['candidate', 'original']
    assert rows[0]['payload'] == b'candidate-v1'


def test_concurrent_conflicting_candidates_cannot_overwrite_winner(tmp_path):
    path = str(tmp_path / 'conflict.sqlite3')
    ident = uuid4().hex
    _seed_job(path, ident)
    context = multiprocessing.get_context('spawn')
    barrier, queue = context.Barrier(2), context.Queue()
    processes = [context.Process(target=_publish_child, args=(path, ident, barrier, queue, payload))
                 for payload in (b'candidate-left', b'candidate-right')]
    for process in processes:
        process.start()
    outcomes = [queue.get(timeout=20) for _ in processes]
    for process in processes:
        process.join(timeout=20)
        assert process.exitcode == 0
    assert sum(item == 'published' for item in outcomes) == 1
    assert sum(item.startswith('ValueError:') for item in outcomes) == 1
    rows = _rows(Store(path), ident)
    assert len(rows) == 2
    assert rows[0]['payload'] in (b'candidate-left', b'candidate-right')


def test_artifact_write_failure_rolls_back_every_role_and_retry_is_safe(tmp_path):
    store = Store(tmp_path / 'failure.sqlite3')
    ident = uuid4().hex
    _seed_job(store.path, ident)
    with store.conn() as db:
        db.execute("""CREATE TRIGGER reject_candidate BEFORE INSERT ON autonomy_versions
                     WHEN NEW.role='candidate' BEGIN SELECT RAISE(ABORT,'simulated storage failure'); END""")

    with pytest.raises(Exception, match='simulated storage failure'):
        publish_versions(store, ident, 'owner', _blobs(), {})
    assert _rows(store, ident) == []

    with store.conn() as db:
        db.execute('DROP TRIGGER reject_candidate')
    publish_versions(store, ident, 'owner', _blobs(), {})
    original = _rows(store, ident)
    assert len(original) == 2 and next(row for row in original if row['role'] == 'original')['payload'] == b'baseline-v1'
    publish_versions(store, ident, 'owner', _blobs(), {})
    assert _rows(store, ident) == original
    with pytest.raises(ValueError, match='different artifact set'):
        publish_versions(store, ident, 'owner', _blobs(b'candidate-replacement'), {})
    assert _rows(store, ident) == original


def test_lineage_mismatch_and_nonrunning_job_are_not_published(tmp_path):
    store = Store(tmp_path / 'lineage.sqlite3')
    ident = uuid4().hex
    _seed_job(store.path, ident)
    payloads = _blobs()
    canonical = lambda raw: hashlib.sha256(json.dumps(json.loads(raw), sort_keys=True, allow_nan=False).encode()).hexdigest()
    # Non-JSON baseline cannot be accepted under a JSON lineage claim.
    with pytest.raises(ValueError, match='valid JSON'):
        publish_versions(store, ident, 'owner', payloads,
                         {'lineage': {'format': 'taskmint.repair-lineage/1'}})
    assert _rows(store, ident) == []

    with store.conn() as db:
        db.execute("UPDATE research_runs SET state='failed' WHERE id=?", (ident,))
    with pytest.raises(InterruptedError, match='no longer active'):
        publish_versions(store, ident, 'owner', payloads, {})
    assert _rows(store, ident) == []


def test_versions_proof_and_completed_state_finalize_in_one_transaction(tmp_path):
    store = Store(tmp_path / 'finalize.sqlite3')
    ident = uuid4().hex
    _seed_job(store.path, ident)
    result = {'proof': {'accepted': True, 'baseline': 2.0, 'candidate': 1.0}}

    publish_versions(store, ident, 'owner', _blobs(), result, finalize=True)

    job = store.scoped('owner')
    with store.conn() as db:
        row = db.execute('SELECT state,result FROM research_runs WHERE id=?', (ident,)).fetchone()
    assert row['state'] == 'completed'
    saved = json.loads(row['result'])
    assert saved['proof']['accepted'] is True
    assert {v['role'] for v in saved['versions']} == {'original', 'candidate'}
    assert len(_rows(job, ident)) == 2


def test_failed_run_hides_orphaned_candidate_versions(tmp_path):
    store = Store(tmp_path / 'orphan-hidden.sqlite3')
    ident = uuid4().hex
    _seed_job(store.path, ident)
    with store.conn() as db:
        for blob in _blobs():
            db.execute('INSERT INTO autonomy_versions VALUES (?,?,?,?,?,?,?)',
                       (ident, 'owner', blob['role'], blob['format'], blob['filename'], blob['payload'],
                        hashlib.sha256(blob['payload']).hexdigest()))
        db.execute("UPDATE research_runs SET state='failed',error='interrupted' WHERE id=?", (ident,))

    jobs = AutonomyJobs(store.scoped('owner'))

    assert jobs.versions(ident) == []
    payload, filename, _ = jobs.download(ident, 'selected')
    assert payload == b'baseline-v1'
    assert filename == 'original.json'
