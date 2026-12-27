import json
import hashlib
import numpy as np
import pytest

from backend.demo import synthetic


def test_safe_conversion_preserves_original_predictions_and_preprocessing():
    from autonomy.tabular import load_package, package_for
    for task in ('regression', 'classification'):
        from adapters.tabular import Model
        model_raw, raw = synthetic(task)
        model = Model.model_validate_json(model_raw)
        original = model.model_dump()
        adapter, meta = load_package(original)
        x = np.random.default_rng(2).normal(size=(10, len(model.features)))
        transformed = (x - meta['mean']) / meta['scale']
        actual = adapter.predict(transformed)
        if task == 'classification':
            actual = actual[:, 1]
        assert np.allclose(model.predict(x), actual)
        restored, other = load_package(package_for(adapter, meta))
        assert np.allclose(restored.predict(transformed), adapter.predict(transformed))


def test_split_excludes_test_from_observed_and_keeps_duplicate_vectors_together():
    from autonomy.tabular import prepare
    model, raw = synthetic('regression')
    adapter, meta, observed, test, manifest = prepare(json.loads(model), raw, 42)
    assert set(manifest['train']).isdisjoint(manifest['test'])
    assert not hasattr(observed, 'test_y')
    assert len(test['y']) == len(manifest['test'])
    assert manifest['preprocessing']['source'] == 'uploaded_model_unchanged'


def test_untrusted_model_rejects_pickle_and_unknown_fields():
    from autonomy.tabular import load_package
    for value in ({'format':'pickle','path':'evil.pkl'}, {'version':'taskmint.mlp/1','execute':'x'}):
        with pytest.raises(ValueError):
            load_package(value)


def test_uploaded_repair_isolates_baseline_and_records_candidate_lineage(monkeypatch):
    from autonomy import runner
    from autonomy.tabular import prepare
    from backend.demo import synthetic
    from repair3.engine import candidate, fingerprint

    raw_model, raw_data = synthetic('regression')
    payload = json.loads(raw_model)
    original, _, _, _, _, _ = prepare(payload, raw_data, 42, include_memory=True)
    original_digest = fingerprint(original)
    original_payload_digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def hostile_search(observed, baseline_copy, config, memory, emit):
        frozen = candidate(baseline_copy.clone())
        baseline_copy.model.coef_[...] += 1000
        frozen_digest = hashlib.sha256(json.dumps(__import__('repair3.engine', fromlist=['checkpoint']).checkpoint(frozen), sort_keys=True, allow_nan=False).encode()).hexdigest()
        return {'candidate': frozen, 'lineage': {'format':'taskmint.repair-lineage/1',
                'baseline_adapter_sha256':original_digest,'candidate_checkpoint_sha256':frozen_digest},
                'trials': [{'initial_checkpoint_sha256': original_digest, 'candidate_checkpoint_sha256':frozen_digest}],
                'investigation': {}, 'costs': {'trial_cap': config['trials']}}

    monkeypatch.setattr('reliable.search.improve', hostile_search, raising=False)
    monkeypatch.setattr('autonomy.memory.collect', lambda *args: [])
    result, _ = runner.run_uploaded(payload, raw_data,
        {'seed':42, 'seconds':2, 'metric':'mae', 'max_regression':.07, 'trials':1, 'epochs':1})

    assert result['original']['sha256'] == original_payload_digest
    assert result['lineage']['baseline_adapter_sha256'] == original_digest
    assert result['lineage']['candidate_parent_sha256'] == original_digest
    assert result['lineage']['strategy_trial_parent_sha256'] == [original_digest]
    assert result['lineage']['selected_version'] == result['selected']['version']
    assert fingerprint(original) == original_digest


def test_uploaded_repair_rejects_forged_candidate_lineage(monkeypatch):
    from autonomy import runner
    from autonomy.tabular import prepare
    from backend.demo import synthetic
    from repair3.engine import candidate, fingerprint

    raw_model, raw_data = synthetic('regression')
    payload = json.loads(raw_model)
    baseline, _, _, _, _, _ = prepare(payload, raw_data, 42, include_memory=True)
    baseline_digest = fingerprint(baseline)
    wrong_parent = '0' * 64

    def forged_search(observed, baseline_copy, config, memory, emit):
        frozen = candidate(baseline_copy.clone())
        frozen_digest = hashlib.sha256(json.dumps(__import__('repair3.engine', fromlist=['checkpoint']).checkpoint(frozen), sort_keys=True, allow_nan=False).encode()).hexdigest()
        return {'candidate': frozen, 'lineage': {'format':'taskmint.repair-lineage/1',
                'baseline_adapter_sha256':wrong_parent,'candidate_checkpoint_sha256':frozen_digest},
                'trials': [{'initial_checkpoint_sha256': wrong_parent, 'candidate_checkpoint_sha256':frozen_digest}], 'investigation': {}, 'costs': {}}

    monkeypatch.setattr('reliable.search.improve', forged_search, raising=False)
    with pytest.raises(ValueError, match='lineage'):
        runner.run_uploaded(payload, raw_data,
            {'seed':42, 'seconds':2, 'metric':'mae', 'max_regression':.07, 'trials':1, 'epochs':1})
    assert fingerprint(baseline) == baseline_digest
