import numpy as np
import pytest

from evaluator.service import _predict, _score, _verify_model, canonical, digest


def test_safe_checkpoint_forward_pass_and_aggregate_regression_metrics():
    artifact = {"format": "taskmint.benchmark-mlp/1", "hidden_activation": "relu",
                "weights": [[[1.]], [[2.]]], "biases": [[0.], [1.]], "classes": None}
    pred = _predict(artifact, np.array([[0.], [1.], [2.]]), "regression", 0, 0., 1.)
    assert pred.tolist() == [1., 3., 5.]
    assert _score(np.array([1., 3., 4.]), pred, "regression") == {"metric": "mae", "value": pytest.approx(1 / 3), "rmse": pytest.approx(1 / np.sqrt(3)), "n": 3}


def test_safe_binary_classification_logits_return_only_probability_metrics():
    artifact = {"format": "taskmint.benchmark-mlp/1", "hidden_activation": "relu",
                "weights": [[[1.]], [[1.]]], "biases": [[0.], [-1.]], "classes": [0, 1], "temperature": 1.}
    pred = _predict(artifact, np.array([[0.], [2.]]), "classification", 2, 0., 1.)
    assert pred.shape == (2, 2)
    assert np.allclose(pred.sum(axis=1), 1.)
    metrics = _score(np.array([0, 1]), pred, "classification")
    assert metrics["metric"] == "log_loss" and metrics["n"] == 2
    assert "labels" not in metrics and "predictions" not in metrics


@pytest.mark.parametrize("artifact", [
    {"format": "pickle", "hidden_activation": "relu", "weights": [], "biases": []},
    {"format": "taskmint.benchmark-mlp/1", "hidden_activation": "tanh", "weights": [[[1.]], [[1.]]], "biases": [[0.], [0.]]},
    {"format": "taskmint.benchmark-mlp/1", "hidden_activation": "relu", "weights": [[[float("nan")]], [[1.]]], "biases": [[0.], [0.]]},
])
def test_reject_unsupported_or_nonfinite_candidate(artifact):
    with pytest.raises((ValueError, TypeError)):
        _verify_model(artifact)


def test_canonical_artifact_digest_is_stable():
    left = {"b": 2, "a": 1}
    assert canonical(left) == canonical({"a": 1, "b": 2})
    assert digest(left) == digest({"a": 1, "b": 2})
