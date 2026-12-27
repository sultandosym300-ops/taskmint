import io
import json
import zipfile
import pytest
import numpy as np
import worlds10.training as bridge
from worlds10.learning import Policy, CONDITIONS
from worlds10.training import run_task
from worlds10.engine import WorldSpec
from worlds10.learning import train


def test_core_bridge_trains_and_exports_numeric_policy():
    events = []
    result = run_task({'request': 'simulate warehouse navigation', 'budget_steps': 256, 'seed': 17, 'seconds': 10}, events.append)
    assert result['training']['training_steps'] == 256
    assert result['proof']['selection_split'] == 'validation_only'
    assert result['proof']['final_test_used_for_selection'] is False
    assert result['candidate']['episodes'] == 30
    assert result['proof']['candidate_frozen_before_test'] is True
    assert result['proof']['clusters'] == 6
    assert {item['role'] for item in result['artifact_blobs']} == {'original', 'candidate'}
    for item in result['artifact_blobs']:
        with zipfile.ZipFile(io.BytesIO(item['payload'])) as archive:
            assert 'inference.py' in archive.namelist()
            assert not any(name.endswith(('.pkl','.pickle','.pt')) for name in archive.namelist())
    assert any(event['type'] == 'export_ready' for event in events)


def _report(value, condition_override=None):
    rows = [{'seed': 2100000+seed, 'condition': condition, 'return': (condition_override[1] if condition_override and condition == condition_override[0] else value),
             'success': 0, 'collisions': 0, 'energy': 0, 'steps': 32}
            for seed in range(6) for condition in CONDITIONS]
    return {'episodes':len(rows), 'mean_return':float(np.mean([r['return'] for r in rows])),
            'success_rate':0., 'mean_collisions':0., 'rows':rows}


def test_validation_gain_cannot_promote_final_test_regression(monkeypatch):
    calls = []
    def fake_train(*args, **kwargs):
        calls.append('train')
        assert kwargs['strategy'] == 'fixed'
        return {'policy':Policy(17).to_dict(), 'training_steps':256, 'final_test_used_for_curriculum':False}
    monkeypatch.setattr(bridge, 'train', fake_train)
    reports = iter([_report(0), _report(10), _report(0), _report(-2)])
    def fake_evaluate(*args, **kwargs):
        calls.append('evaluate')
        return next(reports)
    monkeypatch.setattr(bridge, 'evaluate', fake_evaluate)
    events = []
    result = bridge.run_task({'seed':17, 'budget_steps':256, 'seconds':10}, events.append)
    assert result['proof']['validation_passed'] is True
    assert result['proof']['accepted'] is False
    assert result['proof']['final_test_used_for_curriculum'] is False
    assert events[-1]['selected'] == 'original'
    assert calls == ['train', 'evaluate', 'evaluate', 'evaluate', 'evaluate']


def test_condition_regression_blocks_positive_overall_gain():
    proof = bridge.promotion_gate(_report(0), _report(3, ('heavy', -2)), True)
    assert proof['mean_return_gain'] > 0
    assert proof['clusters'] == 6
    assert proof['accepted'] is False
    assert any(item['condition'] == 'heavy' and item['regression'] for item in proof['conditions'])


def test_seed_cluster_confidence_blocks_one_lucky_seed():
    before, after = _report(0), _report(0)
    for row in after['rows']:
        row['return'] = 20 if row['seed'] == 2100000 else -1
    proof = bridge.promotion_gate(before, after, True)
    assert proof['mean_return_gain'] > 0
    assert proof['interval'][0] < 0
    assert proof['accepted'] is False


def test_paired_consistent_gain_can_pass_conditional_gate():
    proof = bridge.promotion_gate(_report(0), _report(2), True)
    assert proof['accepted'] is True
    assert proof['interval'] == [2.,2.]


def test_final_test_never_reenters_opt_in_adaptive_training(monkeypatch):
    calls = []
    def fake_train(*args, **kwargs):
        assert kwargs['strategy'] == 'adaptive'
        calls.append('train')
        return {'policy':Policy(17).to_dict(),'training_steps':256,'final_test_used_for_curriculum':False}
    reports = iter([_report(0),_report(2),_report(0),_report(2)])
    def fake_evaluate(*args, **kwargs):
        calls.append('evaluate')
        return next(reports)
    monkeypatch.setattr(bridge,'train',fake_train)
    monkeypatch.setattr(bridge,'evaluate',fake_evaluate)
    result = bridge.run_task({'strategy':'adaptive','seed':17})
    assert calls == ['train','evaluate','evaluate','evaluate','evaluate']
    assert result['proof']['final_test_used_for_curriculum'] is False


def test_world_checkpoint_is_sealed_and_valid_resume_continues(tmp_path):
    directory = tmp_path/'world-job'
    first = train(WorldSpec(horizon=32, obstacles=0), budget_steps=256, seed=29,
                  strategy='fixed', directory=directory, seconds=10)
    assert first['training_steps'] == 256
    assert len(first['checkpoint_sha256']) == 64
    resumed = train(WorldSpec(horizon=32, obstacles=0), budget_steps=512, seed=29,
                    strategy='fixed', directory=directory, resume=True, seconds=10)
    assert resumed['training_steps'] == 512


def test_tampered_or_missing_world_checkpoint_is_rejected_without_overwrite(tmp_path):
    directory = tmp_path/'world-job'
    first = train(WorldSpec(horizon=32, obstacles=0), budget_steps=256, seed=31,
                  strategy='fixed', directory=directory, seconds=10)
    path = directory/'checkpoint.json'
    original = path.read_bytes()
    tampered = json.loads(original)
    tampered['policy']['weights'][0][0] += 1
    path.write_text(json.dumps(tampered), encoding='utf-8')
    with pytest.raises(ValueError, match='integrity check failed'):
        train(WorldSpec(horizon=32, obstacles=0), budget_steps=512, seed=31,
              strategy='fixed', directory=directory, resume=True, seconds=10)
    assert path.read_bytes() != original
    path.unlink()
    with pytest.raises(ValueError, match='missing or corrupt'):
        train(WorldSpec(horizon=32, obstacles=0), budget_steps=512, seed=31,
              strategy='fixed', directory=directory, resume=True, seconds=10)
