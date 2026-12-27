import importlib.util
import json
import numpy as np
import pytest


def test_optional_sb3_is_real_and_has_standalone_numeric_export(tmp_path):
    pytest.importorskip('stable_baselines3', reason='Optional SB3 research dependency is not installed')
    from worlds10.engine import WorldSpec
    from worlds10.sb3_baseline import run_sb3
    result = run_sb3(WorldSpec(obstacles=0,horizon=32), 256, 11, [2100001], tmp_path)
    assert result['training_steps'] == 256
    assert result['final']['episodes'] == 5
    assert len(result['policy']['action_weight']) == 2
    state = json.loads((tmp_path/'policy.json').read_text())
    assert np.isfinite(np.array(state['action_weight'])).all()
    module_spec = importlib.util.spec_from_file_location('standalone_sb3_controller', tmp_path/'inference.py')
    module = importlib.util.module_from_spec(module_spec); module_spec.loader.exec_module(module)
    controller = module.Controller(tmp_path/'policy.json')
    observation = np.arange(16)/16
    assert np.allclose(controller.predict(observation), np.clip(np.array(state['action_weight'])@observation+state['action_bias'], -1, 1))
