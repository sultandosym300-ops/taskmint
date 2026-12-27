import time
import json
from uuid import uuid4

from fastapi.testclient import TestClient

from backend.main import create_app


def account(client, name):
    response = client.post('/api/v1/auth/register', json={'email':name+'@example.test','password':'platform-ten-passphrase','confirm_password':'platform-ten-passphrase'})
    assert response.status_code == 201, response.text
    client.headers['X-CSRF-Token'] = response.json()['csrfToken']


def test_owner_scoped_request_to_model_job_and_export(tmp_path):
    with TestClient(create_app(tmp_path/'core.sqlite3',False)) as client:
        assert client.get('/api/v1/platform10/jobs').status_code == 401
        account(client,'core10')
        plan = client.post('/api/v1/platform10/plan',json={'request':'Train a wine classifier'})
        assert plan.status_code == 200, plan.text
        assert plan.json()['status'] == 'ready'
        response = client.post('/api/v1/platform10/jobs',json={'request':'Train a wine classifier','seconds':15})
        assert response.status_code == 201, response.text
        ident = response.json()['id']
        deadline = time.monotonic()+35
        while time.monotonic()<deadline:
            job = client.get('/api/v1/platform10/jobs/'+ident).json()
            if job['state'] in ('completed','failed'):
                break
            time.sleep(.1)
        assert job['state'] == 'completed', job
        assert job['result']['metrics']['candidate']['accuracy'] > .75
        for version in ('original','candidate','selected'):
            exported = client.get(f'/api/v1/platform10/jobs/{ident}/export?version={version}')
            assert exported.status_code == 200, exported.text
            assert exported.content[:2] == b'PK'
        assert client.post('/api/v1/platform10/jobs/'+ident+'/resume').status_code == 422
        client.post('/api/v1/auth/logout')
        account(client,'core10other')
        assert client.get('/api/v1/platform10/jobs').json() == []
        for suffix in ('','/export'):
            assert client.get('/api/v1/platform10/jobs/'+ident+suffix).status_code == 404


def test_rejects_unknown_unsafe_and_unattested_inputs(tmp_path):
    with TestClient(create_app(tmp_path/'invalid.sqlite3',False)) as client:
        account(client,'core10invalid')
        for payload in ({'request':'Control medical robot'}, {'request':'wine','seconds':999}, {'request':'wine','owner':'other'}, {'request':'tabular classification','dataset':'csv','csv_text':'x,label\n1,a\n'}):
            response = client.post('/api/v1/platform10/jobs',json=payload)
            assert response.status_code == 422, response.text
        assert client.post('/api/v1/platform10/knowledge/search',json={'source':'internal','query':'http://127.0.0.1'}).status_code == 422


def test_durable_checkpoint_resume_and_single_continuation(tmp_path):
    from backend.store import Store, now
    from platform10.core import run_task
    import pytest
    checkpoints = []
    def stop(event):
        if event.get('type') == 'checkpoint':
            checkpoints.append(event)
            raise InterruptedError('simulated process interruption')
    config = {'request':'wine classification','seed':17,'seconds':10,'protocol':'platform10'}
    with pytest.raises(InterruptedError):
        run_task(config,stop)
    path = tmp_path/'resume.sqlite3'
    with TestClient(create_app(path,False)) as client:
        account(client,'core10resume')
        store, ident = Store(path), uuid4().hex
        with store.conn() as db:
            owner = db.execute('SELECT id FROM users WHERE email=?',('core10resume@example.test',)).fetchone()[0]
            db.execute('INSERT INTO research_runs VALUES (?,?,?,?,?,?,?,?,?)',(ident,owner,'cancelled',json.dumps(config),'[]',None,None,now(),now()))
            db.execute('INSERT INTO research_events(run,at,payload) VALUES (?,?,?)',(ident,now(),json.dumps(checkpoints[-1])))
        response = client.post('/api/v1/platform10/jobs/'+ident+'/resume')
        assert response.status_code == 201, response.text
        continued = response.json()['id']
        deadline = time.monotonic()+30
        while time.monotonic()<deadline:
            job = client.get('/api/v1/platform10/jobs/'+continued).json()
            if job['state'] in ('completed','failed'):
                break
            time.sleep(.1)
        assert job['state'] == 'completed',job
        assert job['result']['resume']['restored_candidates'] == 1
        rejected = client.post('/api/v1/platform10/jobs/'+ident+'/resume')
        assert rejected.status_code == 422
        assert 'continuation' in rejected.text
