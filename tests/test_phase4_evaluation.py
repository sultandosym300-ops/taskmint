import pytest

from research.runner import run_benchmark


def test_research_intelligence_method_is_budgeted_validation_only_and_audited():
    report = run_benchmark({
        "datasets": ["wine"], "seeds": [17], "methods": ["research_intelligence"],
        "trials": 3, "epochs": 2, "seconds": 8, "hidden": 8,
        "metric": "auto", "memory_warmup": False,
    })
    row = report["rows"][0]
    assert row["method"] == "research_intelligence"
    assert row["costs"]["training_runs"] <= 3
    assert row["costs"]["epochs"] <= 6
    assert len(row["decision_audit"]) == row["costs"]["training_runs"]
    assert len({str(t["params"]) for t in row["trials"]}) == len(row["trials"])
    for decision in row["decision_audit"]:
        assert decision["chosen"] is not None
        assert "alternatives" in decision and "memory_digest" in decision
        assert decision["test_data_used"] is False
        assert not ({"test_loss", "test_metrics", "test_predictions"} & decision.keys())
    assert row["test_access_before_freeze"] is False


def test_research_intelligence_selection_replays_deterministically():
    config = {"datasets": ["wine"], "seeds": [23], "methods": ["research_intelligence"],
              "trials": 3, "epochs": 2, "seconds": 8, "hidden": 8,
              "metric": "auto", "memory_warmup": False}
    first = run_benchmark(config)["rows"][0]
    second = run_benchmark(config)["rows"][0]
    assert [d["selected_key"] for d in first["decision_audit"]] == [d["selected_key"] for d in second["decision_audit"]]
    assert first["test_loss"] == second["test_loss"]

import time

from fastapi.testclient import TestClient
from backend.main import create_app


def test_research_intelligence_api_persists_immutable_decisions(tmp_path):
    with TestClient(create_app(tmp_path / 'phase4.sqlite3', False)) as client:
        response = client.post('/api/v1/auth/register', json={
            'email': 'phase4@example.test', 'password': 'research-passphrase-2026',
            'confirm_password': 'research-passphrase-2026'})
        assert response.status_code == 201
        client.headers['X-CSRF-Token'] = response.json()['csrfToken']
        started = client.post('/api/v1/benchmarks', json={
            'datasets': ['wine'], 'seeds': [17], 'methods': ['taskmint_cold', 'research_intelligence'],
            'trials': 2, 'epochs': 2, 'seconds': 8, 'hidden': 16, 'metric': 'auto',
            'memory_warmup': False})
        assert started.status_code == 201, started.text
        ident = started.json()['id']
        deadline = time.monotonic() + 25
        while time.monotonic() < deadline:
            run = client.get('/api/v1/benchmarks/' + ident).json()
            if run['state'] in ('completed', 'failed'):
                break
            time.sleep(.1)
        assert run['state'] == 'completed', run
        decisions = run['decisions']
        assert len(decisions) == 2
        assert all(d['payload']['test_data_used'] is False for d in decisions)
        assert len({d['decision_id'] for d in decisions}) == 2
        assert all(d['sha256'] for d in decisions)
        assert [e['type'] for e in run['events']].count('research_decision') == 2
        assert len(run['result']['rows'][0]['decision_audit']) == 2
