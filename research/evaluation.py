"""Pure evaluation functions. This module cannot fit or select a model."""
import numpy as np
from scipy.stats import t
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, log_loss, precision_score,
                             r2_score, recall_score, roc_auc_score)


def individual_loss(y, prediction, metric):
    if metric in ("mae", "rmse"):
        return np.abs(y - prediction) if metric == "mae" else (y - prediction) ** 2
    if metric == "error_rate":
        return (prediction.argmax(axis=1) != y).astype(float)
    if metric == "log_loss":
        return -np.log(np.clip(prediction[np.arange(len(y)), y.astype(int)], 1e-12, 1))
    raise ValueError("Unsupported metric")


def loss(y, prediction, metric):
    value = float(individual_loss(y, prediction, metric).mean())
    return float(np.sqrt(value)) if metric == "rmse" else value


def diagnose(y, prediction, task):
    if task == "regression":
        residual = prediction - y
        return {"mae": loss(y, prediction, "mae"), "rmse": loss(y, prediction, "rmse"),
                "r2": float(r2_score(y, prediction)), "mean_residual": float(residual.mean()),
                "overprediction_fraction": float(np.mean(residual > 0)),
                "underprediction_fraction": float(np.mean(residual < 0)),
                "residual_quantiles": np.quantile(residual, [.05, .25, .5, .75, .95]).tolist()}
    labels = prediction.argmax(axis=1)
    confidence = prediction.max(axis=1)
    bins = []
    ece = 0.
    # Assign one integer bin per row; floating additions can leave gaps at .6.
    bin_index = np.minimum((confidence * 10).astype(int), 9)
    for index in range(10):
        mask = bin_index == index
        if mask.any():
            accuracy, certainty = float(np.mean(labels[mask] == y[mask])), float(confidence[mask].mean())
            ece += mask.mean() * abs(accuracy - certainty)
            bins.append({"low": index / 10, "rows": int(mask.sum()), "accuracy": accuracy, "confidence": certainty})
    auc = None
    try:
        if len(np.unique(y)) == prediction.shape[1]:
            value = float(roc_auc_score(y, prediction[:, 1] if prediction.shape[1] == 2 else prediction,
                                       multi_class="ovr", average="macro"))
            auc = value if np.isfinite(value) else None
    except ValueError:
        auc = None
    return {"accuracy": float(accuracy_score(y, labels)),
            "precision": float(precision_score(y, labels, average="macro", zero_division=0)),
            "recall": float(recall_score(y, labels, average="macro", zero_division=0)),
            "f1": float(f1_score(y, labels, average="macro", zero_division=0)),
            "log_loss": float(log_loss(y, prediction, labels=np.arange(prediction.shape[1]))),
            "confusion_matrix": confusion_matrix(y, labels, labels=np.arange(prediction.shape[1])).tolist(),
            "roc_auc": auc, "calibration_ece": float(ece), "calibration_bins": bins}


def interval(values, seed=0):
    values = np.asarray(values, float)
    mean = float(values.mean())
    if len(values) < 2:
        return {"mean": mean, "low": None, "high": None, "n": len(values), "status": "single_seed"}
    radius = float(t.ppf(.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values)))
    return {"mean": mean, "low": mean - radius, "high": mean + radius, "n": len(values),
            "status": "conditional_seed_interval_not_independent_dataset_evidence"}


def paired_proof(y, before, after, metric, groups, seed, comparisons=1):
    rng = np.random.default_rng(seed + 910)
    samples = rng.integers(0, len(y), (500, len(y)))
    a, b = individual_loss(y, before, metric), individual_loss(y, after, metric)
    left, right = a[samples].mean(axis=1), b[samples].mean(axis=1)
    gains = np.sqrt(left) - np.sqrt(right) if metric == "rmse" else left - right
    # Family-wise correction for the baseline comparisons in this task.
    alpha = .05 / max(comparisons, 1)
    bounds = np.quantile(gains, [alpha / 2, 1 - alpha / 2]).tolist()
    slices = []
    for label in np.unique(groups):
        mask = groups == label
        base, candidate = loss(y[mask], before[mask], metric), loss(y[mask], after[mask], metric)
        slices.append({"group": str(label), "rows": int(mask.sum()), "baseline": base,
                       "candidate": candidate, "delta": candidate - base,
                       "guarded": int(mask.sum()) >= 12,
                       "regression": int(mask.sum()) >= 12 and candidate > base * 1.07})
    return {"baseline": loss(y, before, metric), "candidate": loss(y, after, metric),
            "gain": loss(y, before, metric) - loss(y, after, metric), "interval": bounds,
            "confidence": 1 - alpha, "multiplicity": "Bonferroni across non-original arms",
            "groups": slices, "accepted": bounds[0] > 0 and not any(s["regression"] for s in slices),
            "status": "conditional_on_this_split_not_cross_dataset_proof"}
