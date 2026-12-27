from fastapi.testclient import TestClient
from backend.main import create_app


def test_resources_symbolic_worlds_and_advice_are_authenticated_and_bounded(tmp_path):
    with TestClient(create_app(tmp_path/'tools.sqlite3', False)) as client:
        assert client.get('/api/v1/resources').status_code == 401
        login = client.post('/api/v1/auth/register', json={'email':'tools@example.test','password':'private-local-passphrase','confirm_password':'private-local-passphrase'})
        assert login.status_code == 201
        client.headers['X-CSRF-Token'] = login.json()['csrfToken']
        resources = client.get('/api/v1/resources').json()
        assert resources['ram_total_bytes'] > 0 and resources['logical_cpus'] > 0
        assert resources['cloud_gpu_required'] is False and resources['gpu_tested'] is False
        task = client.get('/api/v1/agent-lab/tasks/physics/12').json()
        result = client.post('/api/v1/agent-lab/verify', json={'family':'physics','seed':12,'actions':task['reference']})
        assert result.json()['outcome']['passed']
        advice = client.post('/api/v1/scientist/advice', json={'provider':'gemini','model':'example','api_key':'not-a-real-key','consent':False})
        assert advice.status_code == 422 and 'consent' in advice.json()['detail']
        assert client.post('/api/v1/scientist/advice', json={'provider':'ollama','model':'remote-cloud'}).status_code == 422
        assert client.post('/api/v1/agent-lab/verify', json={'family':'physics','seed':12,'actions':['x'*121]}).status_code == 422
