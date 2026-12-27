import json

import pytest

from platform10.local_planner import parse_proposal, validate_proposal
from platform10.core import plan_request


def test_model_output_is_an_untrusted_enum_not_executable_code():
    assert parse_proposal('sms') == 'sms'
    assert parse_proposal('{"adapter":"csv_classification"}') == 'csv_classification'
    for output in ('os.system("calc")','{"adapter":"sms","code":"run"}','{"adapter":[]}','robot','sms then run python','```python\nprint(1)\n```'):
        assert parse_proposal(output) is None


def test_model_cannot_override_safety_or_domain_constraints():
    for request in ('medical classification','Control a drone','run arbitrary code','cats versus dogs'):
        assert validate_proposal(request,'sms',{}) is None
    assert validate_proposal('Categorize rows in my uploaded table','csv_classification',{'dataset':'csv','csv_text':'x,label\n1,a\n'}) == 'csv_classification'
    assert validate_proposal('Categorize rows in my uploaded table','csv_classification',{}) is None
    assert validate_proposal('Determine grape cultivar from chemical measurements','wine',{}) == 'wine'


def test_opt_in_missing_local_model_abstains_without_downloading(monkeypatch):
    import platform10.local_planner as helper
    monkeypatch.setattr(helper,'suggest_adapter',lambda request:{'status':'unavailable','reason':'not_prepared'})
    result = plan_request('Categorize rows in my uploaded table',dataset='csv',csv_text='x,label\n1,a\n',use_local_planner=True)
    assert result['status'] == 'unsupported'
    assert result['local_planner']['reason'] == 'not_prepared'


def test_local_proposal_passes_the_same_deterministic_plan_validation(monkeypatch):
    import platform10.local_planner as helper
    monkeypatch.setattr(helper,'suggest_adapter',lambda request:{'status':'proposed','adapter':'csv_classification','raw_output':'csv_classification'})
    plan = plan_request('Categorize rows in my uploaded table',dataset='csv',csv_text='x,label\n1,a\n',use_local_planner=True)
    assert plan['adapter'] == 'csv_classification'
    assert plan['status'] == 'ready'
    assert plan['local_planner']['authority'] == 'advisory_validated_catalog_only'
    unsafe = plan_request('Control a medical drone',use_local_planner=True)
    assert unsafe['status'] == 'unsupported'


def test_isolated_inference_is_offline_and_has_hard_timeout(monkeypatch):
    import platform10.local_planner as helper
    from types import SimpleNamespace
    calls = []
    monkeypatch.setattr(helper,'resource_status',lambda **kwargs:{'status':'ready'})
    def execute(command,**kwargs):
        calls.append((command,kwargs))
        return SimpleNamespace(returncode=0,stdout=json.dumps({'status':'proposed','adapter':'sms'}))
    monkeypatch.setattr(helper.subprocess,'run',execute)
    assert helper.suggest_adapter('Filter mobile inbox junk')['adapter'] == 'sms'
    command, options = calls[0]
    assert command[-1] == '--infer'
    assert options['timeout'] == 30
    assert options['env']['HF_HUB_OFFLINE'] == '1'
    assert options['env']['TRANSFORMERS_OFFLINE'] == '1'
    assert options.get('shell',False) is False


def test_cached_files_are_integrity_checked_before_loading(monkeypatch,tmp_path):
    import platform10.local_planner as helper
    import hashlib
    monkeypatch.setattr(helper,'CACHE',tmp_path)
    expected = hashlib.sha256(b'weights').hexdigest()
    monkeypatch.setattr(helper,'FILES',{'model.safetensors':(20,expected)})
    path = tmp_path/'model.safetensors'
    path.write_bytes(b'weights')
    assert helper.resource_status(verify=True)['status'] == 'ready'
    path.write_bytes(b'changed')
    assert helper.resource_status(verify=True)['invalid'] == ['model.safetensors']
