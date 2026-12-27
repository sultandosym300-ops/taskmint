"""Two bounded numeric model families; checkpoints never deserialize Python objects."""
from copy import deepcopy

import numpy as np
from sklearn.linear_model import SGDClassifier, SGDRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor

DEFAULT = {"lr": .003, "decay": .0001, "batch": 64, "robust": False}


class Adapter:
    def __init__(self, family, task, features, classes, hidden, seed, target_mean, target_scale):
        self.family, self.task = family, task
        self.classes, self.hidden, self.input_features = classes, hidden, features
        self.target_mean, self.target_scale, self.seed = target_mean, target_scale, seed
        self.feature_map, self.params = [], dict(DEFAULT)
        if family == "mlp":
            kind = MLPClassifier if task == "classification" else MLPRegressor
            self.model = kind(hidden_layer_sizes=(hidden,), activation="relu", solver="adam",
                              learning_rate_init=.003, alpha=.0001, batch_size=64, random_state=seed,
                              max_iter=1, early_stopping=False)
        else:
            kind = SGDClassifier if task == "classification" else SGDRegressor
            self.model = kind(loss="log_loss" if task == "classification" else "squared_error",
                              learning_rate="constant", eta0=.003, alpha=.0001, random_state=seed,
                              shuffle=True, max_iter=1, tol=None)

    def clone(self):
        return deepcopy(self)

    def _x(self, x):
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.input_features or not 1 <= len(x) <= 20_000:
            raise ValueError("Invalid adapter input shape")
        if not np.isfinite(x).all() or np.abs(x).max() > 1e8:
            raise ValueError("Inputs must be bounded finite numbers")
        if self.feature_map:
            x = np.column_stack([x, *[x[:, a] * x[:, b] for a, b in self.feature_map]])
            if not np.isfinite(x).all() or np.abs(x).max() > 1e8:
                raise ValueError("Derived features exceed safe numeric bounds")
        return x

    def configure(self, params):
        if not isinstance(params, dict) or set(params) - set(DEFAULT):
            raise ValueError("Unsupported adapter parameter")
        p = {**self.params, **params}
        if (not isinstance(p["lr"], (float, int)) or not 1e-6 <= p["lr"] <= .2
                or not isinstance(p["decay"], (float, int)) or not 0 <= p["decay"] <= 1
                or not isinstance(p["batch"], int) or not 1 <= p["batch"] <= 512
                or not isinstance(p["robust"], bool)):
            raise ValueError("Invalid adapter training settings")
        self.params = p
        if self.family == "mlp":
            self.model.set_params(learning_rate_init=p["lr"], alpha=p["decay"], batch_size=p["batch"])
            if hasattr(self.model, "_optimizer"):
                del self.model._optimizer
        else:
            self.model.set_params(eta0=p["lr"], alpha=p["decay"],
                                  loss="log_loss" if self.task == "classification" else "huber" if p["robust"] else "squared_error")
            if hasattr(self.model, "t_"):
                self.model.t_ = 1.
        return self

    def fit_epoch(self, x, y, weights=None):
        values = self._x(x)
        if self.family == "mlp":
            self.model.batch_size = min(self.params["batch"], len(values))
        target = np.asarray(y, dtype=float)
        if target.shape != (len(values),) or not np.isfinite(target).all() or np.abs(target).max() > 1e10:
            raise ValueError("Targets must be bounded finite scalars")
        if self.task == "classification" and not np.isin(target, np.arange(self.classes)).all():
            raise ValueError("Targets must be registered integer classes")
        weight = np.ones(len(target)) if weights is None else np.asarray(weights, dtype=float).copy()
        if weight.shape != target.shape or not np.isfinite(weight).all() or np.any(weight < 0) or weight.sum() <= 0:
            raise ValueError("Invalid sample weights")
        if self.params["robust"] and self.family == "mlp" and hasattr(self.model, "coefs_"):
            before = self.predict(x)
            residual = (np.abs(target - before) if self.task == "regression"
                        else 1 - before[np.arange(len(target)), target.astype(int)])
            weight *= np.clip(1 / (1 + residual / max(float(np.median(residual)), 1e-8)), .1, 1)
        if self.task == "regression":
            self.model.partial_fit(values, (target - self.target_mean) / self.target_scale, sample_weight=weight)
        else:
            self.model.partial_fit(values, target.astype(int), classes=np.arange(self.classes), sample_weight=weight)
        return self

    def predict(self, x):
        values = self._x(x)
        if self.task == "classification":
            return self.model.predict_proba(values)
        return self.model.predict(values) * self.target_scale + self.target_mean

    def evaluate(self, x, y, metric):
        from research.evaluation import diagnose, loss
        if metric not in (('mae','rmse') if self.task=='regression' else ('log_loss','error_rate')):
            raise ValueError('Metric does not match the adapter task')
        prediction=self.predict(x)
        return {'primary_loss':loss(np.asarray(y),prediction,metric),'metrics':diagnose(np.asarray(y),prediction,self.task)}

    def checkpoint(self):
        if self.family == "mlp":
            weights, biases = self.model.coefs_, self.model.intercepts_
        else:
            coef = np.atleast_2d(self.model.coef_)
            weights, biases = [coef.T], [np.atleast_1d(self.model.intercept_)]
        result = {"format": "taskmint.repair3-model/1", "family": self.family, "task": self.task,
                  "input_features": self.input_features, "classes": self.classes, "hidden": self.hidden,
                  "seed": self.seed, "target_mean": self.target_mean, "target_scale": self.target_scale,
                  "feature_map": [list(pair) for pair in self.feature_map], "params": dict(self.params),
                  "weights": [np.asarray(w).tolist() for w in weights],
                  "biases": [np.asarray(b).tolist() for b in biases]}
        if not all(np.isfinite(w).all() and np.abs(w).max() <= 1e8 for w in [*weights, *biases]):
            raise ValueError("Model parameters became nonfinite or out of bounds")
        return result

    def parameter_count(self):
        payload = self.checkpoint()
        return sum(np.asarray(w).size for w in [*payload["weights"], *payload["biases"]])

    def capacity_change(self):
        result = self.clone()
        old_count = self.parameter_count()
        if self.family == "mlp":
            old_width = self.model.coefs_[0].shape[1]
            new_width = min(128, max(old_width + 2, old_width * 2))
            if new_width == old_width:
                raise ValueError("MLP capacity is already at its safe maximum")
            rng = np.random.default_rng(self.seed + 1001)
            incoming = rng.normal(0, np.sqrt(2 / self.input_features), (self.input_features, new_width - old_width))
            result.model.coefs_[0] = np.column_stack([result.model.coefs_[0], incoming])
            result.model.coefs_[1] = np.vstack([result.model.coefs_[1], np.zeros((new_width - old_width, result.model.coefs_[1].shape[1]))])
            result.model.intercepts_[0] = np.r_[result.model.intercepts_[0], np.zeros(new_width - old_width)]
            result.hidden = new_width
            result.model.hidden_layer_sizes = (new_width,)
            mapping = "Old hidden units copied; new incoming weights seeded and outgoing weights zero."
        else:
            additions = [(a, b) for a in range(min(self.input_features, 3)) for b in range(a, min(self.input_features, 3))
                         if (a, b) not in self.feature_map]
            if not additions:
                raise ValueError("Derived feature expansion is already installed")
            result.feature_map += additions
            coefficient = result.model.coef_
            result.model.coef_ = np.concatenate([coefficient, np.zeros((*coefficient.shape[:-1], len(additions)))], axis=-1)
            result.model.n_features_in_ += len(additions)
            mapping = "Existing linear coefficients copied; derived quadratic terms have zero coefficients."
        result.configure(result.params)
        return result, {"mapping": mapping, "function_preserving": True, "fresh_refit": False,
                        "old_parameters": old_count, "new_parameters": result.parameter_count()}


def build(family, task, features, classes, hidden, seed, target_mean=0., target_scale=1.):
    if family not in ("mlp", "linear") or task not in ("regression", "classification"):
        raise ValueError("Supported adapters are mlp/linear regression/classification")
    if (not isinstance(features, int) or not 1 <= features <= 128 or not isinstance(hidden, int) or not 1 <= hidden <= 128
            or not isinstance(seed, int) or not 0 <= seed < 2**31 - 1
            or not isinstance(classes, int) or (not 2 <= classes <= 16 if task == "classification" else classes != 0)
            or not np.isfinite([target_mean, target_scale]).all() or abs(target_mean) > 1e10
            or not 1e-8 <= target_scale <= 1e10):
        raise ValueError("Invalid adapter architecture or target transform")
    return Adapter(family, task, features, classes, hidden, seed, float(target_mean), float(target_scale))


def from_checkpoint(payload):
    allowed = {"format", "family", "task", "input_features", "classes", "hidden", "seed", "target_mean", "target_scale",
               "feature_map", "params", "weights", "biases"}
    if not isinstance(payload, dict) or set(payload) != allowed or payload["format"] != "taskmint.repair3-model/1":
        raise ValueError("Expected a numeric TaskMint 3 adapter checkpoint")
    try:
        result = build(payload["family"], payload["task"], payload["input_features"], payload["classes"], payload["hidden"],
                       payload["seed"], payload["target_mean"], payload["target_scale"])
        feature_map = payload["feature_map"]
        if not isinstance(feature_map, list) or len(feature_map) > 6:
            raise ValueError("Invalid feature map")
        if any(not isinstance(pair, list) or len(pair) != 2 or any(not isinstance(i, int) or not 0 <= i < result.input_features for i in pair) for pair in feature_map):
            raise ValueError("Invalid derived features")
        result.feature_map = [tuple(pair) for pair in feature_map]
        if result.family == "mlp" and feature_map:
            raise ValueError("MLP checkpoints cannot contain derived feature maps")
        outputs = 1 if result.classes <= 2 else result.classes
        width = result.input_features + len(result.feature_map)
        shapes = [(width, result.hidden), (result.hidden, outputs)] if result.family == "mlp" else [(width, outputs)]
        if len(payload["weights"]) != len(shapes) or len(payload["biases"]) != len(shapes):
            raise ValueError("Invalid checkpoint layers")
        weights, biases = [np.asarray(w, float) for w in payload["weights"]], [np.asarray(b, float) for b in payload["biases"]]
        if any(w.shape != shape or b.shape != (shape[1],) or not np.isfinite(w).all() or not np.isfinite(b).all()
               or max(np.abs(w).max(), np.abs(b).max()) > 1e8 for w, b, shape in zip(weights, biases, shapes)):
            raise ValueError("Invalid numeric checkpoint weights")
        n = max(2, result.classes)
        result.fit_epoch(np.zeros((n, result.input_features)), np.arange(n) % result.classes if result.classes else np.full(n, result.target_mean))
        if result.family == "mlp":
            result.model.coefs_, result.model.intercepts_ = weights, biases
        else:
            result.model.coef_ = weights[0].T if result.task == "classification" else weights[0][:, 0]
            result.model.intercept_ = biases[0]
        result.configure(payload["params"])
        return result
    except (TypeError, KeyError, OverflowError) as exc:
        raise ValueError("Malformed numeric checkpoint") from exc
