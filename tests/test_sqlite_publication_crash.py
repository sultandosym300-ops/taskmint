"""Process-death checks for SQLite artifact publication transactions."""
import hashlib
import json
import multiprocessing
import time
from uuid import uuid4

from backend.store import Store, now
from backend.autonomy import AutonomyJobs
from backend.autonomy import publish_versions


def _seed(path, ident):
    store = Store(path)
    store.setup()
    at = now()
    with store.conn() as db:
        db.execute('INSERT INTO users(id,email,password,created) VALUES (?,?,?,?)',
                   ('owner', f'{ident}@example.test', 'unused', at))
        db.execute('INSERT INTO research_runs VALUES (?,?,?,?,?,?,?,?,?)',
                   (ident, 'owner', 'running', '{"protocol":"autonomy"}', '[]', None, None, at, at))


def _die_during_publication(path, ident, queue, wait):
    """Hold a real write transaction after its first role has been inserted."""
    store = Store(path)
    with store.conn() as db:
        db.execute('BEGIN IMMEDIATE')
        payload = b'baseline-after-crash'
        db.execute('INSERT INTO autonomy_versions VALUES (?,?,?,?,?,?,?)',
                   (ident, 'owner', 'original', 'json', 'original.json', payload,
                    hashlib.sha256(payload).hexdigest()))
        queue.put('baseline-inserted-inside-uncommitted-transaction')
        wait.wait(20)
        payload = b'candidate-after-crash'
        db.execute('INSERT INTO autonomy_versions VALUES (?,?,?,?,?,?,?)',
                   (ident, 'owner', 'candidate', 'json', 'candidate.json', payload,
                    hashlib.sha256(payload).hexdigest()))


def _die_after_confirmed_publication(path, ident, queue, wait):
    original = json.dumps({'version': 'baseline'}, sort_keys=True).encode()
    candidate = json.dumps({'version': 'candidate'}, sort_keys=True).encode()
    baseline_hash = hashlib.sha256(original).hexdigest()
    candidate_hash = hashlib.sha256(candidate).hexdigest()
    result = {'proof': {'accepted': True, 'baseline': 2.0, 'candidate': 1.0},
              'lineage': {'format': 'taskmint.repair-lineage/1',
                          'baseline_payload_sha256': baseline_hash,
                          'baseline_adapter_sha256': baseline_hash,
                          'candidate_parent_sha256': baseline_hash,
                          'candidate_artifact_sha256': candidate_hash}}
    blobs = [
        {'role': 'original', 'format': 'json', 'filename': 'original.json', 'payload': original},
        {'role': 'candidate', 'format': 'json', 'filename': 'candidate.json', 'payload': candidate},
    ]
    publish_versions(Store(path), ident, 'owner', blobs, result, finalize=True)
    queue.put('publication-transaction-committed')
    wait.wait(20)


def test_process_death_mid_sqlite_publication_rolls_back_all_roles(tmp_path):
    path = str(tmp_path / 'publication-crash.sqlite3')
    ident = uuid4().hex
    _seed(path, ident)
    context = multiprocessing.get_context('spawn')
    queue, wait = context.Queue(), context.Event()
    child = context.Process(target=_die_during_publication, args=(path, ident, queue, wait))
    child.start()
    try:
        assert queue.get(timeout=10) == 'baseline-inserted-inside-uncommitted-transaction'
        # Ensure the open writer transaction has not committed any visible row.
        store = Store(path)
        with store.conn() as db:
            assert db.execute('SELECT COUNT(*) FROM autonomy_versions WHERE run=?', (ident,)).fetchone()[0] == 0
        child.terminate()
        child.join(timeout=10)
        assert not child.is_alive()
    finally:
        if child.is_alive():
            child.kill()
            child.join(timeout=10)
    # Reopen a fresh SQLite connection just as the new service process would.
    store = Store(path)
    store.setup()
    jobs = AutonomyJobs(store.scoped('owner'))
    jobs.recover()
    first = jobs.get(ident)
    jobs.recover()
    second = jobs.get(ident)
    with store.conn() as db:
        assert db.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
        assert db.execute('SELECT COUNT(*) FROM autonomy_versions WHERE run=?', (ident,)).fetchone()[0] == 0
        state = db.execute('SELECT state FROM research_runs WHERE id=?', (ident,)).fetchone()[0]
        assert state == 'failed'
    assert first['state'] == 'failed' and second['state'] == 'failed'


def test_process_death_after_publication_commit_preserves_complete_proof(tmp_path):
    path = str(tmp_path / 'publication-ack-crash.sqlite3')
    ident = uuid4().hex
    _seed(path, ident)
    context = multiprocessing.get_context('spawn')
    queue, wait = context.Queue(), context.Event()
    child = context.Process(target=_die_after_confirmed_publication, args=(path, ident, queue, wait))
    child.start()
    try:
        assert queue.get(timeout=10) == 'publication-transaction-committed'
        child.terminate()
        child.join(timeout=10)
        assert not child.is_alive()
    finally:
        if child.is_alive():
            child.kill()
            child.join(timeout=10)
    store = Store(path)
    store.setup()
    jobs = AutonomyJobs(store.scoped('owner'))
    jobs.recover()
    first = jobs.get(ident)
    jobs.recover()
    second = jobs.get(ident)
    assert first['state'] == second['state'] == 'completed'
    assert first['result']['proof']['accepted'] is True
    assert len(jobs.versions(ident)) == 2
    assert len(jobs.versions(ident)) == 2
    with store.conn() as db:
        assert db.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
        assert db.execute('SELECT COUNT(*) FROM autonomy_versions WHERE run=?', (ident,)).fetchone()[0] == 2
