"""Losses, validation diagnostics and deterministic intervention ranking."""
import numpy as np
from scipy.stats import mannwhitneyu

METRICS = {"regression": ("mae", "rmse"), "classification": ("log_loss", "error_rate")}


def losses(y, p, metric):
    if metric == "mae":
        return np.abs(p - y)
    if metric == "rmse":
        return (p - y) ** 2
    if metric == "log_loss":
        p = np.clip(p, 1e-7, 1 - 1e-7)
        return -(y * np.log(p) + (1 - y) * np.log1p(-p))
    if metric == "error_rate":
        return ((p >= .5) != y).astype(float)
    raise ValueError("Unsupported metric")


def score(values, metric, axis=None):
    mean = np.mean(values, axis=axis)
    return np.sqrt(mean) if metric == "rmse" else mean


def diagnostic(y, p, groups, metric):
    error = losses(y, p, metric)
    overall = float(score(error, metric))
    slices = []
    for group in np.unique(groups):
        mask = groups == group
        part, rest = error[mask], error[~mask]
        raw_p = (float(mannwhitneyu(part, rest, alternative="greater").pvalue)
                 if min(len(part), len(rest)) >= 12 else None)
        slices.append({"group": str(group), "rows": len(part),
                       "loss": float(score(part, metric)), "p": raw_p})
    number_tested = sum(item["p"] is not None for item in slices)
    for item in slices:
        item["adjusted_p"] = min(1., item["p"] * number_tested) if item["p"] is not None else None
    slices.sort(key=lambda item: (-item["loss"], item["group"]))
    flagged = any(item["adjusted_p"] is not None and item["adjusted_p"] < .05 for item in slices)
    return {"baseline": overall, "rows": len(error), "slices": slices,
            "pattern": "slice_gap" if flagged else "global_error",
            "interpretation": "Groups are associated with loss; the comparisons do not identify a cause."
                              if flagged else "No group had a detected higher loss after correction."}


def acquisition(diag, train_groups):
    # A relative acquisition heuristic, recorded with its cost assumption.
    priorities = []
    n = len(train_groups)
    for item in diag["slices"]:
        count = int(np.sum(train_groups == item["group"]))
        rows = item["rows"]
        severity = item["loss"] / max(diag["baseline"], 1e-9)
        score_value = severity * np.sqrt(1 + n / max(count, 1)) / np.sqrt(rows)
        priorities.append({"group": item["group"], "train_rows": count, "validation_rows": rows,
                           "priority": float(score_value), "unit_cost": 1,
                           "request": "Collect independently measured labels for new examples in this group."})
    return sorted(priorities, key=lambda item: -item["priority"])


def plan(task, diag, memory, metric, budget_seconds=45, input_width=1, baseline_parameters=10):
    methods = [
        {"id": "nonlinear", "width": 20, "lr": .012, "decay": .0002, "weighted": False,
         "reason": "Fit nonlinear feature interactions with one compact ReLU layer.", "priority": 3.},
        {"id": "regularized", "width": 12, "lr": .008, "decay": .018, "weighted": False,
         "reason": "Reduce variance with a smaller network and stronger weight decay.", "priority": 2.},
        {"id": "balanced", "width": 24, "lr": .009, "decay": .001, "weighted": True,
         "reason": "Rebalance training groups with bounded inverse-frequency weights.", "priority": 1.},
        {"id": "finetune", "width": 0, "lr": .004, "decay": .0001, "weighted": False,
         "reason": "Fine-tune a copy of the imported weights with a low learning rate.", "priority": 1.5},
    ]
    if diag["pattern"] == "slice_gap":
        methods[2]["priority"] += 1.5
    for method in methods:
        hints = [row for row in memory if row["task"] == task and row["pattern"] == diag["pattern"]
                 and row["metric"] == metric and row["method"] == method["id"]]
        outcomes = [np.tanh(row["validation_gain"]) for row in hints]
        bonus = float(np.mean(outcomes)) * 2.5 if outcomes else 0.
        parameters = ((input_width + 2) * method["width"] + 1) if method["width"] else baseline_parameters
        cost_weight = max(0., (20 - budget_seconds) / 15)
        method["priority"] += bonus - cost_weight * np.log1p(parameters / 24)
        method["parameters"] = parameters
        method["matching_cases"] = len(hints)
    return sorted(methods, key=lambda method: (-method["priority"], method["id"]))
