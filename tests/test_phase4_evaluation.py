import time

import pytest
from fastapi.testclient import TestClient
from backend.main import create_app
from research.data import load_task, load_selection_bundle, save_selection_bundle
from research.runner import run_benchmark, run_selection_benchmark


def _selection_run(config, path):
    bundles = {}
    for dataset in config['datasets']:
        for seed in config['seeds']:
            bundle = path / f'{dataset}-{seed}.npz'
            save_selection_bundle(load_task(dataset, seed).selection, bundle)
            bundles[(dataset, seed)] = bundle
    return run_selection_benchmark(config, lambda dataset, seed: load_selection_bundle(bundles[(dataset, seed)]))


def test_local_holdout_evaluation_is_disabled():
    with pytest.raises(RuntimeError, match='independent evaluator'):
        run_benchmark({'datasets': ['wine']})


def test_research_intelligence_selection_is_budgeted_and_audited(tmp_path):
    report = _selection_run({
        'datasets': ['wine'], 'seeds': [17], 'methods': ['research_intelligence'],
        'trials': 3, 'epochs': 2, 'seconds': 8, 'hidden': 8,
        'metric': 'auto', 'memory_warmup': False,
    }, tmp_path)
    row = report['rows'][0]
    assert row['method'] == 'research_intelligence'
    assert row['costs']['training_runs'] <= 3
    assert row['costs']['epochs'] <= 6
    assert len(row['decision_audit']) == row['costs']['training_runs']
    assert len({str(t['params']) for t in row['trials']}) == len(row['trials'])
    for decision in row['decision_audit']:
        assert decision['chosen'] is not None
        assert 'alternatives' in decision and 'memory_digest' in decision
        assert decision['test_data_used'] is False
        assert not ({'test_loss', 'test_metrics', 'test_predictions'} & decision.keys())
    assert 'test_loss' not in row and 'test_metrics' not in row


def test_research_intelligence_selection_replays_deterministically(tmp_path):
    config = {'datasets': ['wine'], 'seeds': [23], 'methods': ['research_intelligence'],
              'trials': 3, 'epochs': 2, 'seconds': 8, 'hidden': 8,
              'metric': 'auto', 'memory_warmup': False}
    first = _selection_run(config, tmp_path / 'first')['rows'][0]
    second = _selection_run(config, tmp_path / 'second')['rows'][0]
    assert [d['selected_key'] for d in first['decision_audit']] == [d['selected_key'] for d in second['decision_audit']]
    assert first['artifact_sha256'] == second['artifact_sha256']


def test_phase5_api_blocks_job_creation_when_independent_linux_controller_is_unavailable(tmp_path):
    with TestClient(create_app(tmp_path / 'phase5.sqlite3', False)) as client:
        response = client.post('/api/v1/auth/register', json={
            'email': 'phase5@example.test', 'password': 'research-passphrase-2026',
            'confirm_password': 'research-passphrase-2026'})
        assert response.status_code == 201
        client.headers['X-CSRF-Token'] = response.json()['csrfToken']
        started = client.post('/api/v1/benchmarks', json={
            'datasets': ['wine'], 'seeds': [17], 'methods': ['taskmint_cold', 'research_intelligence'],
            'trials': 2, 'epochs': 2, 'seconds': 8, 'hidden': 16, 'metric': 'auto',
            'memory_warmup': False})
        assert started.status_code == 503
        assert 'dedicated Linux controller identity UID 10001' in started.json()['detail']
        assert client.get('/api/v1/benchmarks').json() == []
