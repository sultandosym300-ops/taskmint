"""Safe adapter contracts: real fits, exact restore and mapped capacity changes."""
import json

import numpy as np
import pytest

from repair3.adapters import build, from_checkpoint


@pytest.mark.parametrize("family", ["mlp", "linear"])
@pytest.mark.parametrize("task", ["regression", "classification"])
def test_train_clone_reset_restore_and_capacity_mapping(family, task):
    rng = np.random.default_rng(12)
    x = rng.normal(size=(100, 4))
    y = x[:, 0] * 3 + x[:, 1] if task == "regression" else (x[:, 0] > 0).astype(int)
    model = build(family, task, 4, 0 if task == "regression" else 2, 8, 7)
    for _ in range(4):
        model.fit_epoch(x, y)
    original = model.predict(x)
    clone = model.clone().configure({"lr": .015, "decay": .01, "batch": 32, "robust": True})
    assert np.array_equal(original, clone.predict(x))
    clone.fit_epoch(x, y)
    assert not np.array_equal(original, clone.predict(x))
    restored = from_checkpoint(json.loads(json.dumps(model.checkpoint(), allow_nan=False)))
    assert np.allclose(original, restored.predict(x), atol=1e-10, rtol=1e-10)
    restored.fit_epoch(x, y)
    enlarged, mapping = model.capacity_change()
    assert mapping["function_preserving"] and mapping["new_parameters"] > mapping["old_parameters"]
    assert np.allclose(original, enlarged.predict(x), atol=1e-10, rtol=1e-10)
    enlarged.fit_epoch(x, y)
    assert not np.array_equal(original, enlarged.predict(x))
    assert np.array_equal(original, model.predict(x))


def test_multiclass_restore_and_invalid_payloads():
    x = np.random.default_rng(3).normal(size=(60, 3))
    y = np.arange(60) % 3
    for family in ("linear", "mlp"):
        model = build(family, "classification", 3, 3, 8, 4).fit_epoch(x, y)
        assert np.allclose(model.predict(x), from_checkpoint(model.checkpoint()).predict(x), atol=1e-10)
        bad = model.checkpoint()
        bad["weights"][0][0][0] = float("nan")
        with pytest.raises(ValueError):
            from_checkpoint(bad)
    with pytest.raises(ValueError):
        from_checkpoint({"pickle": "malicious"})
    with pytest.raises(ValueError):
        build("arbitrary_python", "regression", 4, 0, 8, 3)
