import numpy as np
import pytest
from sklearn.neural_network import MLPClassifier, MLPRegressor

from adapters.sklearn_export import export_mlp
from adapters.tabular import Model


@pytest.mark.parametrize("classification", [False, True])
def test_export_preserves_sklearn_predictions(classification):
    rng = np.random.default_rng(7)
    x = rng.normal(size=(100, 2))
    y = (x[:, 0] > x[:, 1]).astype(int) if classification else x[:, 0] - 2*x[:, 1]
    cls = MLPClassifier if classification else MLPRegressor
    estimator = cls(hidden_layer_sizes=(6,), random_state=42, solver="lbfgs", max_iter=400).fit(x, y)
    artifact = export_mlp(estimator, ["a", "b"])
    restored = Model.model_validate_json(artifact.model_dump_json())
    expected = estimator.predict_proba(x)[:, 1] if classification else estimator.predict(x)
    np.testing.assert_allclose(restored.predict(x), expected, rtol=1e-10, atol=1e-10)
