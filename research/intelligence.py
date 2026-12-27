"""Deterministic, validation-only research decision helpers.

These heuristics are decision support, not calibrated probabilities or causal
inference. Final-test data is explicitly rejected at this boundary.
"""
from __future__ import annotations

import hashlib
import json
import math
from statistics import mean, pstdev
from typing import Any


TEST_KEYS = {"test", "test_y", "test_loss", "test_metrics", "test_score", "test_predictions"}


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _reject_test_fields(value: Any) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if str(key).lower() in TEST_KEYS:
                raise ValueError("Final test data is forbidden in research selection evidence")
            _reject_test_fields(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _reject_test_fields(item)


def infer_hypotheses(records, min_replicates=3, declared_hypotheses=()):
    """Classify explicit repeated-seed validation hypotheses conservatively.

    Record schema: hypothesis_id, seed, validation_gain, optional interval_low
    and interval_high, completed. Confidence is the observed fraction of
    same-direction completed seeds; it is descriptive, not a probability.
    """
    if type(min_replicates) is not int or min_replicates < 2:
        raise ValueError("min_replicates must be at least 2")
    _reject_test_fields(records)
    grouped = {}
    for row in records:
        if not isinstance(row, dict) or not isinstance(row.get("hypothesis_id"), str) or not row["hypothesis_id"]:
            raise ValueError("Each hypothesis record needs a nonempty hypothesis_id")
        seed = row.get("seed")
        gain = row.get("validation_gain")
        if type(seed) is not int or not isinstance(gain, (int, float)) or not math.isfinite(gain):
            raise ValueError("Hypothesis evidence needs an integer seed and finite validation_gain")
        low = row.get("interval_low")
        high = row.get("interval_high")
        if (low is None) != (high is None):
            raise ValueError("Provide both interval_low and interval_high")
        if low is not None and (not isinstance(low, (int, float)) or not isinstance(high, (int, float))
                                or not math.isfinite(low) or not math.isfinite(high) or low > high):
            raise ValueError("Hypothesis interval is invalid")
        if not row.get("completed", False):
            continue
        grouped.setdefault(row["hypothesis_id"], []).append((seed, float(gain), low, high))
    declared = list(declared_hypotheses or ())
    if any(not isinstance(ident, str) or not ident for ident in declared):
        raise ValueError("Declared hypothesis identifiers must be nonempty strings")
    for ident in declared:
        grouped.setdefault(ident, [])
    output = []
    for ident in sorted(grouped):
        rows = grouped[ident]
        seeds = [row[0] for row in rows]
        if len(set(seeds)) != len(seeds):
            raise ValueError("Hypothesis evidence repeats an evaluation seed")
        gains = [row[1] for row in rows]
        positive = sum(value > 0 for value in gains)
        negative = sum(value < 0 for value in gains)
        n = len(gains)
        if n == 0:
            status = "NOT_TESTED"
        elif n >= min_replicates and positive and negative:
            status = "CONFLICTING_EVIDENCE"
        elif n >= min_replicates and positive == n and all(row[2] is not None and row[2] > 0 for row in rows):
            status = "SUPPORTED"
        elif n >= min_replicates and negative == n and all(row[3] is not None and row[3] < 0 for row in rows):
            status = "REJECTED"
        else:
            status = "INCONCLUSIVE"
        direction = 1 if n and mean(gains) > 0 else -1 if n and mean(gains) < 0 else 0
        confidence = (sum((value > 0 if direction > 0 else value < 0 if direction < 0 else value == 0)
                          for value in gains) / n) if n else None
        output.append({"hypothesis_id": ident, "status": status, "replicates": n,
                       "seeds": sorted(seeds), "mean_validation_gain": mean(gains) if n else None,
                       "validation_gain_sd": pstdev(gains) if n > 1 else None,
                       "descriptive_direction_consistency": confidence,
                       "confidence_interpretation": "Observed seed-direction consistency; not a calibrated probability."})
    return output


def choose_next(candidates, history, remaining_budget, seed=0, excluded_keys=(), variant="full"):
    """Choose a discrete candidate using validation UCB plus information value.

    Budget is in seconds and must be positive to launch. Each candidate uses
    prior validation-only observations. Unseen candidates receive an explicit
    exploration bonus. This is a deterministic finite heuristic, not Bayesian
    optimization and not a guarantee of expected improvement.
    """
    if variant not in {"full", "validation_only", "validation_uncertainty", "validation_cost", "validation_exploration"}:
        raise ValueError("Unknown selector ablation variant")
    if not isinstance(candidates, (list, tuple)) or not isinstance(history, (list, tuple)):
        raise ValueError("candidates and history must be sequences")
    _reject_test_fields(history)
    if not isinstance(remaining_budget, (int, float)) or not math.isfinite(remaining_budget):
        raise ValueError("remaining_budget must be finite seconds")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    normalized = []
    for row in history:
        if not isinstance(row, dict) or not isinstance(row.get("params"), dict):
            raise ValueError("History rows need parameter dictionaries")
        gain, cost = row.get("validation_gain"), row.get("cpu_seconds", 1.)
        if not isinstance(gain, (int, float)) or not math.isfinite(gain):
            raise ValueError("History validation_gain must be finite")
        if not isinstance(cost, (int, float)) or not math.isfinite(cost) or cost < 0:
            raise ValueError("History cpu_seconds must be finite and nonnegative")
        normalized.append({"params": row["params"], "validation_gain": float(gain),
                           "cpu_seconds": max(float(cost), 1e-9), "seed": row.get("seed"),
                           "completed": bool(row.get("completed", True))})
    memory_digest = hashlib.sha256(_canonical(normalized).encode("utf-8")).hexdigest()
    excluded = set(excluded_keys or ())
    if any(not isinstance(key, str) for key in excluded):
        raise ValueError("excluded candidate keys must be canonical strings")
    available = {}
    for params in candidates:
        if not isinstance(params, dict):
            raise ValueError("Each candidate must be a parameter dictionary")
        available[_canonical(params)] = params
    history_by_key = {}
    family_rows = {}
    for row in normalized:
        key = _canonical(row["params"])
        if row["completed"]:
            history_by_key.setdefault(key, []).append(row)
            if "lr" in row["params"]:
                family_rows.setdefault(_canonical(row["params"]["lr"]), []).append(row)
    family_evidence = {}
    for family_key, rows in family_rows.items():
        family_evidence[family_key] = {
            "observations": len(rows),
            "mean_validation_gain": mean(row["validation_gain"] for row in rows),
            "validation_gain_sd": pstdev(row["validation_gain"] for row in rows) if len(rows) > 1 else 0.,
            "mean_cpu_seconds": mean(row["cpu_seconds"] for row in rows),
        }
    estimated_costs = [row["cpu_seconds"] for row in normalized if row["completed"]]
    estimated_cost = mean(estimated_costs) if estimated_costs else 1.
    budget = max(0., float(remaining_budget))
    ranked = []
    for key, params in available.items():
        exact_observations = history_by_key.get(key, [])
        family_key = _canonical(params["lr"]) if "lr" in params else None
        family_observations = family_rows.get(family_key, []) if family_key is not None else []
        observations = exact_observations or family_observations
        count = len(observations)
        gains = [row["validation_gain"] for row in observations]
        avg = mean(gains) if gains else 0.
        uncertainty = pstdev(gains) if count > 1 else 0.
        information = 1. / math.sqrt(count + 1.)
        family_cost = mean(row["cpu_seconds"] for row in family_observations) if family_observations else estimated_cost
        candidate_cost = params.get("estimated_cost_seconds", family_cost)
        if not isinstance(candidate_cost, (int, float)) or not math.isfinite(candidate_cost) or candidate_cost <= 0:
            raise ValueError("Candidate estimated_cost_seconds must be finite and positive")
        # UCB exploration and information bonus are deliberately transparent.
        ucb = avg + math.sqrt(math.log(2. + len(normalized)) / (count + 1.)) * uncertainty
        cost_penalty = candidate_cost / max(budget, 1e-12) if budget > 0 else math.inf
        if variant == "validation_only":
            score = avg
        elif variant == "validation_uncertainty":
            score = ucb
        elif variant == "validation_cost":
            score = avg - .05 * cost_penalty
        elif variant == "validation_exploration":
            score = avg + information
        else:
            score = ucb + information - .05 * cost_penalty
        if key in excluded:
            continue
        ranked.append({"key": key, "params": params, "observations": count,
                       "evidence_source": "exact_candidate" if exact_observations else "learning_rate_family" if family_observations else "prior_only",
                       "mean_validation_gain": avg, "uncertainty": uncertainty,
                       "information_value": information, "estimated_cost_seconds": candidate_cost,
                       "score": score})
    # Stable seed-keyed tie-break avoids a lexical bias toward parameter values
    # such as the smallest learning rate while keeping replay deterministic.
    ranked.sort(key=lambda row: (-row["score"], hashlib.sha256(
        f"{seed}:{row['key']}".encode("utf-8")).hexdigest()))
    affordable = [row for row in ranked if row["estimated_cost_seconds"] <= budget]
    chosen = affordable[0] if affordable and budget > 0 else None
    stop_reason = "estimated_cost_exceeds_remaining_budget" if ranked and not affordable else "zero_budget" if budget <= 0 else "no_candidates" if not ranked else None
    return {"format": "taskmint.research-decision/1", "selection_method": f"deterministic_{variant}_family_fallback",
            "seed": seed, "remaining_budget_seconds": budget, "memory_digest": memory_digest,
            "chosen": chosen["params"] if chosen else None,
            "selected_key": chosen["key"] if chosen else None,
            "expected_gain": chosen["mean_validation_gain"] if chosen else None,
            "uncertainty": chosen["uncertainty"] if chosen else None,
            "information_value": chosen["information_value"] if chosen else 0.,
            "estimated_cost_seconds": chosen["estimated_cost_seconds"] if chosen else 0.,
            "rationale": ("Selected the highest validation-only utility among unseen or previously observed candidates; the information bonus rewards under-observed candidates." if chosen else "Stopped because budget is zero or no candidates remain."),
            "ranking": [{key: value for key, value in row.items() if key != "key"} for row in ranked],
            "alternatives": [row["params"] for row in ranked[1:]],
            "family_evidence": {"lr": family_evidence},
            "uncertainty_basis": "Observed standard deviation of validation gains for exact candidates or, when unseen, the matching learning-rate family; not calibrated prediction uncertainty.",
            "test_data_used": False, "stop_reason": stop_reason}


def fallback_decision(trials, minimum_trials=3, consecutive_non_improvements=3):
    """Stop the adaptive policy after a small, explicit streak of failed trials.

    It returns a decision record only; callers retain the best validated model
    already found and may continue with a separately predeclared baseline.
    This is an operational guard, not a claim that the selector is inferior.
    """
    if not isinstance(trials, (list, tuple)):
        raise ValueError("trials must be a sequence")
    if type(minimum_trials) is not int or minimum_trials < 1 or type(consecutive_non_improvements) is not int or consecutive_non_improvements < 1:
        raise ValueError("fallback thresholds must be positive integers")
    gains = []
    for row in trials:
        gain = row.get("validation_gain") if isinstance(row, dict) else None
        if not isinstance(gain, (int, float)) or not math.isfinite(gain):
            raise ValueError("fallback history contains an invalid validation gain")
        gains.append(float(gain))
    streak = 0
    for gain in reversed(gains):
        if gain > 0:
            break
        streak += 1
    fallback = len(gains) >= minimum_trials and streak >= consecutive_non_improvements
    return {"fallback": fallback, "action": "stop_adaptive_selector_keep_best_validated_candidate" if fallback else "continue_or_budget_stop",
            "reason": "consecutive_validation_non_improvements" if fallback else "insufficient_failure_streak",
            "observed_trials": len(gains), "non_improvement_streak": streak,
            "threshold": consecutive_non_improvements, "test_data_used": False}
