"""Paired test-only comparisons. This module has no training interfaces."""
import numpy as np

from ml.metrics import METRICS, losses, score


def evaluate(baseline, candidate, test, metric, tolerance, seed):
    x, y = test.x, test.y
    before, after = baseline.predict(x), candidate.predict(x)
    a, b = losses(y, before, metric), losses(y, after, metric)
    groups = []
    for label in np.unique(test.groups):
        mask = test.groups == label
        base, new = float(score(a[mask], metric)), float(score(b[mask], metric))
        count = int(mask.sum())
        groups.append({"group": str(label), "rows": count, "baseline": base, "candidate": new,
                       "guarded": count >= 12,
                       "regression": count >= 12 and new > base + tolerance * max(base, 1e-7)})
    rng = np.random.default_rng(seed + 8)
    _, clusters = np.unique([key.hex() for key in test.keys], return_inverse=True)
    totals = np.bincount(clusters)
    base_by_feature = np.bincount(clusters, weights=a)
    candidate_by_feature = np.bincount(clusters, weights=b)
    boot = []
    for _ in range(700):
        sample = rng.integers(0, len(totals), len(totals))
        counts = totals[sample].sum()
        aa, bb = base_by_feature[sample].sum() / counts, candidate_by_feature[sample].sum() / counts
        boot.append(np.sqrt(aa) - np.sqrt(bb) if metric == "rmse" else aa - bb)
    interval = np.quantile(boot, [.025, .975]).tolist()
    base, new = float(score(a, metric)), float(score(b, metric))
    accepted = interval[0] > 0 and not any(group["regression"] for group in groups)
    scale = np.asarray(baseline.scale)
    # Illustrative input sensitivity, under an explicit invariance assumption.
    noise = rng.normal(0, .025, x.shape) * scale
    perturbed = x + noise
    sensitivity = {"noise_sigma": .025, "baseline_shift": float(np.abs(baseline.predict(perturbed) - before).mean()),
                   "candidate_shift": float(np.abs(candidate.predict(perturbed) - after).mean())}
    return {"metric": metric, "baseline": base, "candidate": new, "gain": base - new,
            "gain_percent": (base - new) / base * 100 if base > 0 else None,
            "interval": interval, "confidence": .95, "accepted": accepted, "rows": len(test.y),
            "groups": groups, "sensitivity": sensitivity, "tolerance": tolerance,
            "reason": ("Paired interval excludes zero and all guarded groups pass." if accepted else
                       "A guarded group exceeded the allowed regression." if any(g["regression"] for g in groups)
                       else "The paired interval did not establish improvement."),
            "secondary": [{"metric": m, "baseline": float(score(losses(y, before, m), m)),
                           "candidate": float(score(losses(y, after, m), m))}
                          for m in METRICS[baseline.task] if m != metric]}
