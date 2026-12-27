import time
import pytest
from fastapi.testclient import TestClient
from backend.main import create_app
from backend.autonomy import AutonomyJobs
from backend.store import Store


def register(client,email):
    r=client.post('/api/v1/auth/register',json={'email':email,'password':'autonomy-test-password','confirm_password':'autonomy-test-password'})
    assert r.status_code==201,r.text
    client.headers['X-CSRF-Token']=r.json()['csrfToken']
    return r.json()


def test_real_upload_train_freeze_proof_download_and_owner_isolation(tmp_path):
    with TestClient(create_app(tmp_path/'jobs.sqlite3',False)) as client:
        assert client.get('/api/v1/autonomy/jobs').status_code==401
        register(client,'autonomy@example.test')
        example=client.post('/api/v1/autonomy/examples/regression').json()
        from backend.demo import synthetic
        original,_=synthetic('regression')
        result=client.post('/api/v1/autonomy/jobs',json={'model':example['model']['id'],'dataset':example['dataset']['id'],'trials':2,'epochs':2,'seconds':5})
        assert result.status_code==201,result.text
        ident=result.json()['id']
        deadline=time.monotonic()+35
        while time.monotonic()<deadline:
            job=client.get('/api/v1/autonomy/jobs/'+ident).json()
            if job['state'] not in ('queued','running'):break
            time.sleep(.1)
        assert job['state']=='completed',job
        assert job['result']['manifest']['test']
        assert any(e.get('type')=='freeze' for e in job['events'])
        assert len(client.get(f'/api/v1/autonomy/jobs/{ident}/versions').json())==2
        downloaded=client.get(f'/api/v1/autonomy/jobs/{ident}/download?version=original')
        assert downloaded.content==original
        assert client.get(f'/api/v1/autonomy/jobs/{ident}/download').status_code==200
        assert client.get(f'/api/v1/benchmarks/{ident}').status_code==404
        client.post('/api/v1/auth/logout')
        register(client,'other-autonomy@example.test')
        assert client.get('/api/v1/autonomy/jobs').json()==[]
        for suffix in ('','/report','/versions','/download'):
            assert client.get('/api/v1/autonomy/jobs/'+ident+suffix).status_code==404
        assert client.post('/api/v1/autonomy/jobs/'+ident+'/cancel').status_code==404


def test_protocol_mismatch_cannot_create_invisible_cross_protocol_job(tmp_path):
    store=Store(tmp_path/'protocol.sqlite3');store.setup()
    with pytest.raises(ValueError,match='protocol'):
        AutonomyJobs(store).create({'protocol':'platform10','seconds':1})


def test_uploaded_holdout_cannot_be_reused_through_legacy_api(tmp_path):
    with TestClient(create_app(tmp_path/'overlap.sqlite3',False)) as client:
        register(client,'overlap@example.test')
        from backend.demo import synthetic
        model,raw=synthetic('regression')
        m=client.post('/api/v1/autonomy/imports/model',content=model).json()['id']
        response=client.post('/api/v1/autonomy/imports/dataset?model='+m,content=raw)
        assert response.status_code==201,response.text
        d=response.json()['id']
        job=client.post('/api/v1/autonomy/jobs',json={'model':m,'dataset':d,'seconds':5}).json()
        client.post('/api/v1/autonomy/jobs/'+job['id']+'/cancel')
        old_model=client.post('/api/v1/imports/model?name=legacy',content=model).json()['id']
        old_data=client.post('/api/v1/imports/dataset?model_id='+old_model+'&name=legacy',content=raw).json()['id']
        reused=client.post('/api/v1/runs',json={'model':old_model,'dataset':old_data,'metric':'mae','seconds':5})
        assert reused.status_code==422,reused.text



def test_platform10_accepts_bounded_real_csv_above_control_message_limit(tmp_path):
    with TestClient(create_app(tmp_path/'csv-plan.sqlite3',False)) as client:
        register(client,'csv-plan@example.test')
        csv='x1,x2,target\n'+''.join(f'{i*.013},{i*.029},{i*.051}\n' for i in range(1200))
        assert len(csv)>16384
        result=client.post('/api/v1/platform10/plan',json={'request':'Train numeric regression','dataset':'csv','csv_text':csv,'target':'target','rights_confirmed':True})
        assert result.status_code==200,result.text
