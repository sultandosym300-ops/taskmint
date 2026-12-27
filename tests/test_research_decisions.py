import hashlib
import json
import sqlite3

import pytest

from backend.benchmarks import Benchmarks
from backend.store import Store


def setup_run(tmp_path):
    store = Store(tmp_path / 'decision.sqlite3', owner='owner')
    store.setup()
    with store.conn() as db:
        db.execute('INSERT INTO users VALUES(?,?,?,?)', ('owner', 'owner@example.test', 'hash', 'now'))
        db.execute('INSERT INTO research_runs VALUES (?,?,?,?,?,?,?,?,?)',
                   ('run1', 'owner', 'running', '{"protocol":"benchmark2"}', '[]', None, None, 'now', 'now'))
    return store


def record():
    return {'decision_id': 'decision-001', 'memory_digest': 'a' * 64,
            'hypothesis_states': [{'id': 'lr-family', 'status': 'INCONCLUSIVE', 'replicates': 1}],
            'candidate_experiments': [{'params': {'lr': .003}, 'utility': .4, 'cost': 1.2}],
            'chosen': {'params': {'lr': .003}}, 'alternatives': [{'params': {'lr': .015}}],
            'reason': 'Highest uncertainty reduction per estimated CPU cost.',
            'budget_before': {'trials': 2, 'cpu_seconds': 4.},
            'budget_after': {'trials': 1, 'cpu_seconds': 2.8}, 'method': 'deterministic-cost-aware-ucb'}


def test_decision_audit_is_append_only_and_exact_replay_is_idempotent(tmp_path):
    store = setup_run(tmp_path)
    jobs = Benchmarks(store)
    first = jobs.record_decision('run1', record())
    replay = jobs.record_decision('run1', record())
    assert replay['decision_id'] == first['decision_id']
    assert replay['sha256'] == first['sha256']
    assert replay['replayed'] is True
    assert len(jobs.get('run1')['decisions']) == 1
    saved = jobs.get('run1')['decisions'][0]
    assert saved['sha256'] == hashlib.sha256(json.dumps(saved['payload'], sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()).hexdigest()

    changed = record() | {'reason': 'silently rewritten'}
    with pytest.raises(ValueError, match='already exists'):
        jobs.record_decision('run1', changed)
    assert len(jobs.get('run1')['decisions']) == 1


def test_decision_audit_rejects_test_outcomes(tmp_path):
    jobs = Benchmarks(setup_run(tmp_path))
    contaminated = record() | {'test_loss': .01}
    with pytest.raises(ValueError, match='test data'):
        jobs.record_decision('run1', contaminated)
    assert jobs.get('run1')['decisions'] == []


def test_decision_audit_rejects_nested_test_metrics(tmp_path):
    jobs = Benchmarks(setup_run(tmp_path))
    contaminated = record() | {'candidate_experiments': [{'params': {'lr': .003}, 'test_metric': .2}]}
    with pytest.raises(ValueError, match='test data'):
        jobs.record_decision('run1', contaminated)


def test_decisions_cannot_be_added_after_run_stops(tmp_path):
    jobs = Benchmarks(setup_run(tmp_path))
    with jobs.store.conn() as db:
        db.execute("UPDATE research_runs SET state='failed' WHERE id='run1'")
    with pytest.raises(InterruptedError):
        jobs.record_decision('run1', record())


def test_decision_payload_tampering_is_reported_on_read(tmp_path):
    store = setup_run(tmp_path)
    jobs = Benchmarks(store)
    jobs.record_decision('run1', record())
    with pytest.raises(sqlite3.IntegrityError, match='immutable'):
        with store.conn() as db:
            db.execute("UPDATE research_decisions SET payload='{}' WHERE run='run1'")
    with store.conn() as db:
        db.execute('DROP TRIGGER research_decisions_no_update')
        db.execute("UPDATE research_decisions SET payload='{}' WHERE run='run1'")
    with pytest.raises(ValueError, match='audit hash mismatch'):
        jobs.get('run1')


def test_decision_audit_allows_explicit_no_test_access_marker(tmp_path):
    jobs = Benchmarks(setup_run(tmp_path))
    payload = record() | {'test_data_used': False}
    assert jobs.record_decision('run1', payload)['replayed'] is False
    assert jobs.get('run1')['decisions'][0]['payload']['test_data_used'] is False
