import importlib.util
import io
import json
import time
import zipfile

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
import numpy as np
import pytest

from backend.store import Store
from backend.worlds10 import router


def test_published_controller_is_labeled_recorded_and_drives_new_physics(client):
    imported=client.post('/api/v1/worlds10/demo')
    assert imported.status_code==201, imported.text
    job=imported.json()
    assert job['progress']['published_example'] is True and job['state']=='completed'
    assert job['progress']['training_steps']>0
    session=client.post('/api/v1/worlds10/sessions',json={'spec':{'seed':123456}}).json()
    result=client.post('/api/v1/worlds10/sessions/'+session['id']+'/step',json={'policy_id':job['id'],'steps':3})
    assert result.status_code==200, result.text
    assert result.json()['state']['step']==3
    assert result.json()['state']['action'] != [0,0]
    assert client.get('/api/v1/worlds10/jobs/'+job['id'],headers={'X-Test-Owner':'bob'}).status_code==404


@pytest.fixture
def client(tmp_path):
    store = Store(tmp_path/'test.sqlite3'); store.setup()
    app = FastAPI(); app.include_router(router(store))
    @app.middleware('http')
    async def identify(request: Request, call_next):
        request.state.session = {'id': request.headers.get('X-Test-Owner', 'alice')}
        return await call_next(request)
    @app.exception_handler(KeyError)
    async def missing(request, error):
        return JSONResponse({'detail': 'Not found'}, status_code=404)
    @app.exception_handler(ValueError)
    async def invalid(request, error):
        return JSONResponse({'detail': str(error)}, status_code=422)
    with TestClient(app) as client: yield client


BASE = '/api/v1/worlds10'


def wait(client, ident, states=('completed', 'paused', 'failed')):
    deadline = time.monotonic()+15
    while time.monotonic() < deadline:
        job = client.get(BASE+'/jobs/'+ident).json()
        if job['state'] in states: return job
        time.sleep(.02)
    raise AssertionError('Local world job did not finish')


def test_live_states_and_isolation(client):
    response = client.post(BASE+'/sessions', json={'spec': {'obstacles': 0}})
    assert response.status_code == 201
    world = response.json()
    assert world['state']['engine'].startswith('MuJoCo')
    ident = world['id']
    path = BASE+'/sessions/'+ident+'/step'
    moved = client.post(path, json={'action': [1,0], 'steps': 12}).json()
    assert moved['state']['step'] == 12
    assert moved['state']['position'][0] > world['state']['position'][0]
    assert len(moved['states']) == 12
    assert client.post(path, json={'action': [1,0]}, headers={'X-Test-Owner': 'bob'}).status_code == 404
    assert client.post(path, json={'action': [2,0]}).status_code == 422
    assert client.post(path, json={'action': [0,0], 'policy_id': 'a'*32}).status_code == 422
    assert client.delete(BASE+'/sessions/'+ident).json()['closed']


def test_training_checkpoint_policy_and_independent_export(client, tmp_path):
    job = client.post(BASE+'/train', json={'spec': {'obstacles': 0, 'horizon': 40}, 'budget_steps': 512}).json()
    ident = job['id']
    completed = wait(client, ident)
    assert completed['state'] == 'completed', completed
    assert completed['progress']['training_steps'] == 512
    assert client.get(BASE+'/jobs/'+ident, headers={'X-Test-Owner': 'bob'}).status_code == 404
    assert client.get(BASE+'/jobs/'+ident+'/export', headers={'X-Test-Owner': 'bob'}).status_code == 404
    exported = client.get(BASE+'/jobs/'+ident+'/export')
    assert exported.status_code == 200
    with zipfile.ZipFile(io.BytesIO(exported.content)) as archive:
        assert set(archive.namelist()) == {'policy.json','inference.py','world-spec.json','training-evidence.json','requirements.txt','README.txt'}
        # Trusted generated inference source is executed in this test; the API
        # never accepts or executes a user-supplied file.
        (tmp_path/'inference.py').write_bytes(archive.read('inference.py'))
        (tmp_path/'policy.json').write_bytes(archive.read('policy.json'))
    module_spec = importlib.util.spec_from_file_location('exported_controller', tmp_path/'inference.py')
    module = importlib.util.module_from_spec(module_spec); module_spec.loader.exec_module(module)
    model = module.Controller(tmp_path/'policy.json')
    assert np.isfinite(model.predict(np.ones(16))).all()
    world = client.post(BASE+'/sessions', json={}).json()
    step = client.post(BASE+'/sessions/'+world['id']+'/step', json={'policy_id': ident, 'steps': 2})
    assert step.status_code == 200
    assert step.json()['policy_id'] == ident
    assert client.post(BASE+'/jobs/'+ident+'/resume', json={'budget_steps': 768}).status_code == 200
    assert wait(client, ident)['progress']['training_steps'] == 768


def test_actual_cancel_and_resume(client):
    job = client.post(BASE+'/train', json={'budget_steps': 100000}).json()
    ident = job['id']
    response = client.post(BASE+'/jobs/'+ident+'/cancel')
    assert response.status_code == 200
    stopped = wait(client, ident)
    assert stopped['state'] == 'paused', stopped
    assert stopped['progress']['training_steps'] < 100000
    assert client.post(BASE+'/jobs/'+ident+'/resume', json={'budget_steps': stopped['progress']['training_steps']+256}).status_code == 200
    assert wait(client, ident)['state'] == 'completed'
