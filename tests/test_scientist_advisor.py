import pytest
from scientist.advisor import advise, validate, public_summary


def test_external_provider_requires_owner_key_and_explicit_consent():
    called = []
    with pytest.raises(ValueError, match='consent'):
        advise({}, provider='gemini', api_key='owner-key', transport=lambda *a: called.append(a))
    assert not called


def test_advice_never_accepts_code_unknown_actions_or_claimed_truth():
    result = validate({'proposals': [{'action_id': 'exec', 'reason': 'run code'},
                                     {'action_id': 'learning_rate', 'reason': 'Compare learning rates'}],
                       'confirmed': True, 'improvement_proven': True})
    assert result['proposals'] == [{'action_id': 'learning_rate', 'reason': 'Compare learning rates'}]
    assert result['authority'] == 'advisory_only'
    assert 'confirmed' not in result and 'improvement_proven' not in result


def test_report_whitelist_excludes_data_text_names_and_keys():
    summary = public_summary({'task': 'classification', 'metric': 'log_loss', 'rows': 100,
                              'email': 'private@example.com', 'dataset': [[1, 2]],
                              'diagnosis': {'overall_state': 'Insufficient evidence', 'raw_rows': [1]},
                              'api_key': 'secret', 'model_name': 'private-project'})
    assert summary == {'task': 'classification', 'metric': 'log_loss', 'rows': 100,
                       'diagnosis_state': 'Insufficient evidence'}


def test_local_advice_uses_fixed_loopback_and_validates_response():
    seen = []
    def transport(url, body, headers):
        seen.append((url, body, headers))
        return {'message': {'content': '{"proposals":[{"action_id":"regularize","reason":"Test generalization"}]}'}}
    result = advise({'rows': 100, 'dataset': 'private'}, model='local-model', transport=transport)
    assert result['status'] == 'available'
    assert result['proposals'][0]['action_id'] == 'regularize'
    assert seen[0][0] == 'http://127.0.0.1:11434/api/chat'
    assert 'private' not in str(seen)


def test_unavailable_local_model_abstains_without_changing_results():
    def transport(*args):
        raise OSError('not running')
    result = advise({}, model='local-model', transport=transport)
    assert result['status'] == 'unavailable' and result['proposals'] == []
