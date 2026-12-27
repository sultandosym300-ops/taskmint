import json
import numpy as np
import pytest

from worlds10.engine import WorldSpec, PhysicsWorld, plan_world
from worlds10.learning import Policy, train, evaluate


def test_specs_reject_code_and_unsupported_physics():
    with pytest.raises(ValueError):
        WorldSpec(family='drone')
    with pytest.raises(ValueError):
        WorldSpec(friction=float('nan'))
    with pytest.raises(ValueError):
        WorldSpec(script='print(1)')
    assert plan_world('Робот на пересеченной местности')['spec']['family'] == 'rough_terrain'
    assert plan_world('drone in city')['supported'] is False
    custom = plan_world('warehouse friction=0.12 mass 2 obstacles 8 seed 11')['spec']
    assert custom['friction'] == .12 and custom['mass'] == 2 and custom['obstacles'] == 8 and custom['seed'] == 11
    with pytest.raises(ValueError): plan_world('warehouse mass -3')


def test_actual_dynamics_seed_and_force():
    spec = WorldSpec(obstacles=0, seed=4)
    first, second = PhysicsWorld(spec), PhysicsWorld(spec)
    assert first.state() == second.state()
    start = first.state()['position'][0]
    for _ in range(8):
        a = first.step([1, 0])
        b = second.step([1, 0])
    assert a[4] == b[4]
    assert first.state()['position'][0] > start + .05
    assert len(a[0]) == 16
    assert a[4]['engine'].startswith('MuJoCo')


def test_collision_and_mass_have_physical_effect():
    a = PhysicsWorld(WorldSpec(obstacles=0, mass=1))
    b = PhysicsWorld(WorldSpec(obstacles=0, mass=8))
    for _ in range(4):
        a.step([1, 0]); b.step([1, 0])
    assert a.state()['velocity'][0] > b.state()['velocity'][0]
    for _ in range(120):
        a.step([-1, 0])
    assert a.state()['position'][0] >= -.05
    assert a.collisions > 0


def test_procedural_families_are_geometrically_distinct():
    worlds = {name: PhysicsWorld(WorldSpec(family=name)) for name in ('warehouse', 'maze', 'rough_terrain', 'mobile_robot')}
    assert worlds['warehouse'].obstacles != worlds['mobile_robot'].obstacles
    assert worlds['maze'].obstacles != worlds['warehouse'].obstacles
    assert worlds['rough_terrain'].terrain
    assert not worlds['warehouse'].terrain
    for env in worlds.values():
        for _ in range(5): env.step([.2,.1])
        assert np.isfinite(env.observation()).all()


def test_real_policy_improves_return_on_unseen_worlds(tmp_path):
    spec = WorldSpec(obstacles=0, horizon=80)
    seeds = [2_100_001, 2_100_019]
    initial = evaluate(spec, Policy(11), seeds, conditions=('nominal',))
    result = train(spec, budget_steps=2048, seed=11, strategy='fixed', directory=tmp_path)
    after = evaluate(spec, Policy.from_dict(result['policy']), seeds, conditions=('nominal',))
    assert after['mean_return'] > initial['mean_return'] + 1


def test_cooperative_wall_deadline_saves_checkpoint(tmp_path):
    result = train(WorldSpec(), budget_steps=100000, directory=tmp_path, seconds=.2)
    assert result['status'] == 'paused'
    assert result['training_steps'] < 100000
    assert (tmp_path/'checkpoint.json').is_file()


def test_learned_export_and_resume(tmp_path):
    spec = WorldSpec(obstacles=0, horizon=48)
    base = Policy(11)
    result = train(spec, budget_steps=384, seed=11, strategy='adaptive', directory=tmp_path)
    saved = json.loads((tmp_path / 'checkpoint.json').read_text())
    policy = Policy.from_dict(saved['policy'])
    assert np.isfinite(policy.weights).all()
    assert not np.array_equal(base.weights, policy.weights)
    assert result['training_steps'] == 384
    assert result['validation_steps'] > 0
    assert result['final_test_used_for_curriculum'] is False
    before = saved['training_steps']
    train(spec, budget_steps=480, seed=11, strategy='adaptive', directory=tmp_path, resume=True)
    assert json.loads((tmp_path / 'checkpoint.json').read_text())['training_steps'] > before
    assert evaluate(spec, policy, [99001], conditions=('nominal',))['episodes'] == 1
