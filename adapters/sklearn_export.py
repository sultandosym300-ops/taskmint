"""Export fitted sklearn ReLU MLP estimators to the bounded TaskMint format."""
import numpy as np
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.utils.validation import check_is_fitted

from adapters.tabular import Layer, Model


def export_mlp(estimator, features, mean=None, scale=None):
    if not isinstance(estimator, (MLPRegressor, MLPClassifier)):
        raise ValueError("Expected a fitted sklearn MLPRegressor or MLPClassifier")
    check_is_fitted(estimator)
    if estimator.activation != "relu":
        raise ValueError("This adapter supports ReLU hidden layers")
    classifier = isinstance(estimator, MLPClassifier)
    if classifier and not np.array_equal(estimator.classes_, [0, 1]):
        raise ValueError("Binary classes must be 0 and 1")
    if estimator.n_outputs_ != 1:
        raise ValueError("Expected one scalar output")
    return Model(
        version="taskmint.mlp/1", task="classification" if classifier else "regression",
        features=features, mean=([0.] * len(features) if mean is None else list(mean)),
        scale=([1.] * len(features) if scale is None else list(scale)),
        layers=[Layer(weights=w.tolist(), bias=b.tolist())
                for w, b in zip(estimator.coefs_, estimator.intercepts_)],
    )
