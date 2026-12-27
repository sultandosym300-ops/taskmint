"""Predeclared statistical templates. No method selection based on observed p-values."""
from __future__ import annotations

import math
from collections import defaultdict

from scipy import stats


def paired_t_required_sample_size(practical_effect, prior_sd, alpha=.05, power=.8, maximum=5000):
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) for value in (practical_effect, prior_sd, alpha, power)):
        raise ValueError("Power inputs must be finite numbers")
    if practical_effect <= 0 or prior_sd <= 0 or alpha <= 0 or alpha >= 1 or power <= 0 or power >= 1:
        raise ValueError("Effect, prior SD, alpha, and power are outside supported bounds")
    standardized = practical_effect / prior_sd
    for n in range(5, maximum + 1):
        df = n - 1
        critical = float(stats.t.ppf(1 - alpha / 2, df))
        ncp = standardized * math.sqrt(n)
        achieved = float(stats.nct.sf(critical, df, ncp) + stats.nct.cdf(-critical, df, ncp))
        if achieved >= power:
            return {"required_pairs": n, "achieved_power": achieved, "standardized_effect": standardized,
                    "alpha": alpha, "target_power": power, "method": "noncentral paired-t two-sided"}
    raise ValueError("Required sample size exceeds configured maximum")


def analyze_paired_continuous(rows, control_arm, candidate_arm, practical_effect_threshold=0.0, alpha=.05):
    if alpha != .05:
        return {"status": "INVALID_DESIGN", "reason": "paired_continuous_t_v1 fixes alpha at 0.05"}
    by_rep = defaultdict(dict)
    for row in rows:
        rep, arm, value = row.get("replicate_id"), row.get("arm"), row.get("value")
        if rep is None or arm not in (control_arm, candidate_arm) or isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            return {"status": "INVALID_DATA", "reason": "malformed or non-finite paired observation"}
        if arm in by_rep[rep]:
            return {"status": "INVALID_DATA", "reason": "duplicate arm observation for replicate"}
        by_rep[rep][arm] = float(value)
    if any(set(pair) != {control_arm, candidate_arm} for pair in by_rep.values()):
        return {"status": "INVALID_DATA", "reason": "incomplete replicate pair"}
    differences = [pair[candidate_arm] - pair[control_arm] for _, pair in sorted(by_rep.items())]
    n = len(differences)
    if n < 5:
        return {"status": "INSUFFICIENT_DATA", "n_pairs": n, "minimum_pairs": 5}
    mean = sum(differences) / n
    sd = stats.tstd(differences)
    if sd == 0:
        low = high = mean
        p_value = 0.0 if mean != 0 else 1.0
    else:
        se = sd / math.sqrt(n)
        critical = float(stats.t.ppf(1 - alpha / 2, n - 1))
        low, high = mean - critical * se, mean + critical * se
        p_value = float(stats.ttest_1samp(differences, 0.0).pvalue)
    return {"status": "ANALYZED", "template": "paired_continuous_t_v1", "n_pairs": n,
            "effect": {"mean_candidate_minus_control": mean, "standardized_paired_effect": mean / sd if sd else (0.0 if mean == 0 else math.copysign(math.inf, mean))},
            "interval_95": [low, high], "p_value": p_value, "alpha": alpha,
            "practical_effect_threshold": practical_effect_threshold,
            "practical_effect_supported": high < -practical_effect_threshold or low > practical_effect_threshold,
            "inference_scope": "replicate-level conditional; population-level inference requires verified independent sampling units",
            "confirmatory_eligible": False}


def holm_adjust(p_values):
    values = [float(p) for p in p_values]
    if any(not math.isfinite(p) or p < 0 or p > 1 for p in values):
        raise ValueError("p-values must be finite and between zero and one")
    order = sorted(range(len(values)), key=lambda i: (values[i], i))
    adjusted = [0.0] * len(values)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (len(values) - rank) * values[idx]))
        adjusted[idx] = running
    return adjusted


def analyze_independent_continuous(rows, control_arm, candidate_arm, practical_effect_threshold=0.0, alpha=.05):
    if alpha != .05:
        return {"status": "INVALID_DESIGN", "reason": "independent_continuous_welch_v1 fixes alpha at 0.05"}
    values = {control_arm: [], candidate_arm: []}
    units = set()
    for row in rows:
        arm, value, unit = row.get("arm"), row.get("value"), row.get("independent_unit")
        if arm not in values or not isinstance(unit, str) or not unit or isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            return {"status": "INVALID_DATA", "reason": "finite observation, arm, and independent_unit are required"}
        if unit in units:
            return {"status": "INVALID_DATA", "reason": "independent unit occurs more than once"}
        units.add(unit)
        values[arm].append(float(value))
    a, b = values[control_arm], values[candidate_arm]
    if min(len(a), len(b)) < 5:
        return {"status": "INSUFFICIENT_DATA", "n_control": len(a), "n_candidate": len(b), "minimum_per_arm": 5}
    effect = sum(b) / len(b) - sum(a) / len(a)
    test = stats.ttest_ind(b, a, equal_var=False)
    va, vb = stats.variation(a) if sum(a) else 0, stats.variation(b) if sum(b) else 0
    del va, vb
    se = math.sqrt(stats.tvar(a) / len(a) + stats.tvar(b) / len(b))
    df_num = (stats.tvar(a) / len(a) + stats.tvar(b) / len(b)) ** 2
    df_den = (stats.tvar(a) / len(a)) ** 2 / (len(a)-1) + (stats.tvar(b) / len(b)) ** 2 / (len(b)-1)
    critical = float(stats.t.ppf(1-alpha/2, df_num/df_den)) if df_den else 0
    return {"status": "ANALYZED", "template": "independent_continuous_welch_v1", "n_control": len(a), "n_candidate": len(b),
            "effect": {"mean_candidate_minus_control": effect, "welch_standardized_effect": effect / math.sqrt((stats.tvar(a)+stats.tvar(b))/2) if stats.tvar(a)+stats.tvar(b) else 0},
            "interval_95": [effect-critical*se, effect+critical*se], "p_value": float(test.pvalue),
            "practical_effect_threshold": practical_effect_threshold}


def analyze_factorial_2x2(rows, outcome="value"):
    """OLS factorial contrasts with distinct, independently sampled experimental units."""
    from numpy import array, mean
    from scipy.stats import t
    cells = {(a, b): [] for a in (0, 1) for b in (0, 1)}
    seen = set()
    for row in rows:
        unit, a, b, value = row.get("independent_unit"), row.get("factor_a"), row.get("factor_b"), row.get(outcome)
        if not isinstance(unit, str) or unit in seen or a not in (0, 1) or b not in (0, 1) or not isinstance(value, (int, float)) or not math.isfinite(value):
            return {"status": "INVALID_DATA", "reason": "factorial records require unique independent units and binary factor levels"}
        seen.add(unit)
        cells[a, b].append(float(value))
    if any(len(cell) < 2 for cell in cells.values()) or len(seen) < 8:
        return {"status": "INSUFFICIENT_DATA", "cell_counts": {str(k): len(v) for k, v in cells.items()}, "minimum_per_cell": 2}
    # Saturated 2x2 means; pooled within-cell variance and t intervals for three preregistered contrasts.
    means = {key: mean(val) for key, val in cells.items()}
    residual = [v - means[key] for key, vals in cells.items() for v in vals]
    df = len(residual) - 4
    mse = sum(x*x for x in residual) / df
    contrasts = {"factor_a": (means[1,0]+means[1,1]-means[0,0]-means[0,1])/2,
                 "factor_b": (means[0,1]+means[1,1]-means[0,0]-means[1,0])/2,
                 "interaction": means[1,1]-means[1,0]-means[0,1]+means[0,0]}
    results = {}
    for name, effect in contrasts.items():
        weights = {(1,0): .5 if name == "factor_a" else 0, (1,1): .5 if name == "factor_a" else 0,
                   (0,1): .5 if name == "factor_b" else 0, (1,1): .5 if name == "factor_b" else 0}
        if name == "factor_a": weights.update({(0,0): -.5, (0,1): -.5})
        elif name == "factor_b": weights.update({(0,0): -.5, (1,0): -.5})
        else: weights = {(1,1): 1, (1,0): -1, (0,1): -1, (0,0): 1}
        se = math.sqrt(mse * sum(w*w/len(cells[key]) for key, w in weights.items()))
        critical = float(t.ppf(.975, df))
        results[name] = {"estimate": float(effect), "interval_95": [float(effect-critical*se), float(effect+critical*se)],
                         "p_value": float(2*t.sf(abs(effect/se), df)) if se else (0.0 if effect else 1.0)}
    return {"status": "ANALYZED", "template": "factorial_2x2_linear_v1", "n_units": len(seen), "cell_counts": {str(k): len(v) for k,v in cells.items()}, "contrasts": results,
            "scope": "independent-unit linear model; balanced replication is not required"}
