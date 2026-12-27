import time

from fastapi.testclient import TestClient

from backend.main import create_app

PASSWORD = 'repair-scientist-passphrase-2026'


def signup(client, email):
    response = client.post('/api/v1/auth/register', json={'email': email, 'password': PASSWORD, 'confirm_password': PASSWORD})
    assert response.status_code == 201
    client.headers['X-CSRF-Token'] = response.json()['csrfToken']


def test_repair_study_requires_auth_real_training_and_protocol_isolation(tmp_path):
    with TestClient(create_app(tmp_path/'scientist.sqlite3', False)) as client:
        assert client.get('/api/v1/repair-studies').status_code == 401
        signup(client, 'scientist@example.test')
        response = client.post('/api/v1/repair-studies', json={
            'suite': 'natural', 'datasets':['wine'], 'families':['linear'], 'seeds':[7],
            'methods':['original','repair3_cold'], 'trials':2, 'epochs':2, 'seconds':5, 'memory_warmup':False})
        assert response.status_code == 201, response.text
        ident = response.json()['id']
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            run = client.get('/api/v1/repair-studies/'+ident).json()
            if run['state'] in ('completed','failed'):
                break
            time.sleep(.1)
        assert run['state'] == 'completed', run
        assert len(run['result']['rows']) == 2
        assert run['events']
        assert client.get('/api/v1/benchmarks').json() == []
        assert client.get('/api/v1/benchmarks/'+ident).status_code == 404
        for format in ('json','csv','pdf'):
            export=client.get(f'/api/v1/repair-studies/{ident}/export/{format}')
            assert export.status_code == 200, export.text
            assert len(export.content)>100
        client.post('/api/v1/auth/logout')
        signup(client, 'other-scientist@example.test')
        assert client.get('/api/v1/repair-studies').json() == []
        for suffix in ('','/export/json','/export/csv','/export/pdf'):
            assert client.get('/api/v1/repair-studies/'+ident+suffix).status_code == 404
        assert client.post('/api/v1/repair-studies/'+ident+'/cancel').status_code == 404


def test_repair_study_rejects_unbounded_or_executable_inputs(tmp_path):
    with TestClient(create_app(tmp_path/'bounded.sqlite3', False)) as client:
        signup(client, 'bounded-scientist@example.test')
        for config in ({'families':['pickle']}, {'issues':['shell']}, {'seeds':[1,1]}, {'code':'import os'}, {'seconds':9999},
                       {'suite':'natural','datasets':['wine'],'metric':'mae'}):
            assert client.post('/api/v1/repair-studies',json=config).status_code == 422


def test_repair_cancel_and_history_survive_logout(tmp_path):
    with TestClient(create_app(tmp_path/'cancel.sqlite3',False)) as client:
        signup(client,'cancel-repair@example.test')
        run=client.post('/api/v1/repair-studies',json={'suite':'natural','datasets':['wine'],'families':['linear'],'seeds':[1]}).json()
        assert client.post('/api/v1/repair-studies/'+run['id']+'/cancel').json()['state']=='cancelled'
        client.post('/api/v1/auth/logout')
        session=client.post('/api/v1/auth/login',json={'email':'cancel-repair@example.test','password':PASSWORD}).json()
        client.headers['X-CSRF-Token']=session['csrfToken']
        assert client.get('/api/v1/repair-studies/'+run['id']).json()['state']=='cancelled'


def test_failed_worker_spawn_is_not_left_running(tmp_path,monkeypatch):
    from backend.benchmarks import Benchmarks
    from backend.store import Store
    from backend.repair_studies import RepairConfig
    from workers.supervisor import Supervisor
    path=tmp_path/'spawn.sqlite3'
    with TestClient(create_app(path,False)) as client:
        signup(client,'spawn-repair@example.test')
        owner=client.get('/api/v1/auth/session').json()['user']['id']
    store=Store(path)
    jobs=Benchmarks(store.scoped(owner),protocol='repair3')
    record=jobs.create(RepairConfig(suite='natural',datasets=['wine'],families=['linear'],seeds=[1]).model_dump())
    internal=Benchmarks(store).claim()
    def unavailable(*args,**kwargs):raise OSError('No subprocess available')
    monkeypatch.setattr('workers.supervisor.subprocess.Popen',unavailable)
    Supervisor(store).execute_benchmark(internal)
    assert jobs.get(record['id'])['state']=='failed'
