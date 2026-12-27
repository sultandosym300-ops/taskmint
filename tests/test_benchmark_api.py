import time

from fastapi.testclient import TestClient

from backend.main import create_app


def account(client, email):
    response = client.post('/api/v1/auth/register', json={
        'email': email, 'password': 'research-passphrase-2026',
        'confirm_password': 'research-passphrase-2026'})
    assert response.status_code == 201
    client.headers['X-CSRF-Token'] = response.json()['csrfToken']


def test_benchmark_requires_auth_and_isolates_jobs(tmp_path):
    with TestClient(create_app(tmp_path / 'bench.sqlite3', False)) as client:
        assert client.get('/api/v1/benchmarks').status_code == 401
        account(client, 'researcher@example.test')
        response = client.post('/api/v1/benchmarks', json={
            'datasets': ['wine'], 'seeds': [7], 'methods': ['original', 'finetune'],
            'trials': 2, 'epochs': 2, 'seconds': 5, 'hidden': 16, 'metric': 'auto'})
        assert response.status_code == 201, response.text
        ident = response.json()['id']
        deadline = time.monotonic() + 25
        while time.monotonic() < deadline:
            run = client.get('/api/v1/benchmarks/' + ident).json()
            if run['state'] in ('completed', 'failed'):
                break
            time.sleep(.1)
        assert run['state'] == 'completed', run
        assert len(run['result']['rows']) == 2
        assert run['events']
        for extension in ('json', 'csv', 'pdf'):
            export = client.get(f'/api/v1/benchmarks/{ident}/export/{extension}')
            assert export.status_code == 200, export.text
            assert len(export.content) > 100
        client.post('/api/v1/auth/logout')
        account(client, 'other@example.test')
        assert client.get('/api/v1/benchmarks').json() == []
        for suffix in ('', '/export/json', '/export/csv', '/export/pdf'):
            assert client.get('/api/v1/benchmarks/' + ident + suffix).status_code == 404
        assert client.post('/api/v1/benchmarks/' + ident + '/cancel').status_code == 404


def test_benchmark_rejects_invalid_or_excessive_work(tmp_path):
    with TestClient(create_app(tmp_path / 'invalid.sqlite3', False)) as client:
        account(client, 'bounded@example.test')
        for config in ({'datasets': ['remote-url']}, {'seeds': [1, 1]},
                       {'methods': ['shell']}, {'trials': 999}):
            assert client.post('/api/v1/benchmarks', json=config).status_code == 422
        assert client.post('/api/v1/benchmarks', json={'seconds': 999999}).status_code == 422


def test_published_study_is_explicit_and_copied_to_own_history(tmp_path):
    with TestClient(create_app(tmp_path / 'reference.sqlite3', False)) as client:
        account(client, 'reference@example.test')
        assert client.get('/api/v1/benchmarks').json() == []
        response = client.post('/api/v1/benchmarks/reference')
        assert response.status_code == 201
        run = response.json()
        assert run['state'] == 'completed'
        assert run['result']['source_report'] == 'published_primary_study'
        assert len(run['result']['rows']) == 90
        assert client.get('/api/v1/benchmarks/' + run['id']).json()['id'] == run['id']


def test_benchmark_cancellation_and_repeated_login_preserve_history(tmp_path):
    with TestClient(create_app(tmp_path / 'cancel.sqlite3', False)) as client:
        account(client, 'cancel@example.test')
        job = client.post('/api/v1/benchmarks', json={'datasets':['wine'], 'seeds':[1], 'trials':12, 'epochs':100}).json()
        response = client.post('/api/v1/benchmarks/' + job['id'] + '/cancel')
        assert response.status_code == 200
        assert response.json()['state'] == 'cancelled'
        client.post('/api/v1/auth/logout')
        session = client.post('/api/v1/auth/login', json={'email':'cancel@example.test','password':'research-passphrase-2026'}).json()
        client.headers['X-CSRF-Token'] = session['csrfToken']
        assert client.get('/api/v1/benchmarks/' + job['id']).json()['state'] == 'cancelled'
        assert client.get('/api/v1/benchmarks/' + job['id'] + '/export/json').status_code == 422


def test_cuda_missing_runtime_is_actionable_before_queuing(tmp_path, monkeypatch):
    from research import torch_engine
    def missing():
        raise RuntimeError('CUDA runtime unavailable; choose CPU or install compatible PyTorch.')
    monkeypatch.setattr(torch_engine, 'ensure_cuda', missing)
    with TestClient(create_app(tmp_path / 'cuda.sqlite3', False)) as client:
        account(client, 'cuda@example.test')
        response = client.post('/api/v1/benchmarks', json={'device':'cuda'})
        assert response.status_code == 422
        assert 'CUDA runtime unavailable' in response.json()['detail']
        assert client.get('/api/v1/benchmarks').json() == []
