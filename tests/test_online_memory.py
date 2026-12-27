import csv,io,json
import numpy as np
from backend.demo import synthetic
from autonomy.tabular import prepare
from autonomy.runner import run_uploaded


def test_five_feature_key_partitions_are_disjoint_and_memory_is_not_search_data():
    raw_model,raw=synthetic('regression')
    model,meta,observed,test,manifest,bank=prepare(json.loads(raw_model),raw,42,include_memory=True)
    parts=[set(manifest[name]) for name in ('train','calibration','validation','memory','test')]
    assert all(a.isdisjoint(b) for i,a in enumerate(parts) for b in parts[i+1:])
    assert set.union(*parts)==set(range(manifest['rows']))
    assert not hasattr(observed,'memory_y') and not hasattr(observed.data,'memory_y')
    assert len(bank['y'])==len(manifest['memory'])>30
    original=json.loads(raw_model)
    assert meta['mean']==original['mean'] and meta['scale']==original['scale']


def test_final_test_label_perturbation_cannot_change_accumulated_memory():
    raw_model,raw=synthetic('regression');model=json.loads(raw_model)
    *_,manifest,bank=prepare(model,raw,42,include_memory=True)
    config={'seed':42,'metric':'mae','seconds':20,'trials':3,'epochs':3,'max_regression':.07,'allowed_interventions':['fine_tune','learning_rate','regularize']}
    before,_=run_uploaded(model,raw,config)
    rows=list(csv.reader(io.StringIO(raw.decode())))
    for index in manifest['test']:rows[index+1][-2]=str(float(rows[index+1][-2])+1000)
    stream=io.StringIO();csv.writer(stream,lineterminator='\n').writerows(rows)
    after,_=run_uploaded(model,stream.getvalue().encode(),config)
    assert before['memory_cases'] and before['memory_cases']==after['memory_cases']
    assert before['manifest']['source_id']==after['manifest']['source_id']
    assert all(row['evidence_partition']=='reserved_memory_control_validation' for row in before['memory_cases'])
    assert all('test_loss' not in row and 'proof' not in row for row in before['memory_cases'])
    assert not any(key.startswith('_') for key in before['selection'])


def test_advisory_controls_are_whitelisted_and_cannot_extend_action_mask():
    from backend.autonomy import Controls
    import pytest
    control=Controls(allowed_interventions=['fine_tune'],advisory_actions=['capacity'])
    assert control.advisory_actions==['capacity']
    with pytest.raises(ValueError):Controls(advisory_actions=['shell_exec'])


def test_memory_evidence_persists_and_explorer_is_owner_isolated(tmp_path):
    from fastapi.testclient import TestClient
    from backend.main import create_app
    import time
    from test_autonomy_api import register
    with TestClient(create_app(tmp_path/'memory.sqlite3',False)) as client:
        assert client.get('/api/v1/autonomy/memory').status_code==401
        register(client,'memory-owner@example.test')
        example=client.post('/api/v1/autonomy/examples/regression').json()
        m,d=example['model']['id'],example['dataset']['id']
        response=client.post('/api/v1/autonomy/jobs',json={'model':m,'dataset':d,'seconds':10,'trials':3,'epochs':3,'advisory_actions':['capacity'],'allowed_interventions':['fine_tune','learning_rate','regularize']})
        assert response.status_code==201,response.text
        ident=response.json()['id'];deadline=time.monotonic()+30
        while time.monotonic()<deadline:
            job=client.get('/api/v1/autonomy/jobs/'+ident).json()
            if job['state'] not in ('queued','running'):break
            time.sleep(.1)
        assert job['state']=='completed',job
        evidence=client.get('/api/v1/autonomy/memory').json()
        assert evidence['cases'] and evidence['exclusions']
        assert not evidence['enabled_by_default']
        assert all('capacity'!=trial['action'] for trial in job['result']['selection']['trials'])
        advice=client.get(f'/api/v1/autonomy/memory?model={m}&dataset={d}').json()['target_advice']
        assert not advice['priors'] and any(row['reason']=='same_or_missing_source' for row in advice['rejected'])
        client.post('/api/v1/auth/logout');register(client,'memory-other@example.test')
        assert client.get('/api/v1/autonomy/memory').json()['cases']==[]
        assert client.get(f'/api/v1/autonomy/memory?model={m}&dataset={d}').status_code==404


def test_memory_evidence_from_partially_overlapping_source_is_rejected():
    from reliable.memory import advise
    row={'source_id':'donor','task':'regression','metric':'mae','classes':0,'family':'linear','features':3,'rows':200,
         'protocol':'taskmint.reliable-memory/1','action':'learning_rate','evidence_feature_keys':['shared'],'validation_gain_fraction':.2}
    context={**row,'source_id':'target','feature_keys':['shared']}
    assert advise(context,[row])['rejected'][0]['reason']=='memory_evidence_overlaps_target_source'


def test_zero_gain_is_inconclusive_not_a_negative_transfer_veto():
    from reliable.memory import advise
    context={'source_id':'target','task':'regression','metric':'mae','classes':0,'family':'linear','features':3,'rows':200}
    donor={**context,'protocol':'taskmint.reliable-memory/1','action':'learning_rate','validation_gain_fraction':.2,
           'control_comparison':{'interval':[.1,.3],'status':'supports_validation_benefit'},'group_check_performed':True,'group_regressions':[]}
    rows=[{**donor,'source_id':'positive'+str(i)} for i in range(3)]
    result=advise(context,[*rows,{**donor,'source_id':'zero','validation_gain_fraction':0,'control_comparison':{'interval':[0,0],'status':'inconclusive'}}])
    assert result['priors']['learning_rate']>0
    assert any(row['reason']=='no_observed_transfer_gain' for row in result['rejected'])


def test_donor_training_feature_overlap_also_blocks_transfer():
    from reliable.memory import advise
    row={'source_id':'donor','task':'regression','metric':'mae','classes':0,'family':'linear','features':3,'rows':200,
         'protocol':'taskmint.reliable-memory/1','action':'learning_rate','source_feature_keys':['overlapping_training_row'],
         'evidence_feature_keys':['fresh_bank_row'],'validation_gain_fraction':.2}
    context={**row,'source_id':'target','feature_keys':['overlapping_training_row']}
    assert advise(context,[row])['rejected'][0]['reason']=='memory_evidence_overlaps_target_source'
