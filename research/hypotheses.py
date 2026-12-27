"""Conservative hypothesis classification over independent replicate results."""


def evaluate_hypothesis_status(hypothesis, rows):
    required = int(hypothesis.get("required_replicates", 5))
    if required < 5 or hypothesis.get("expected_direction") not in {"lower", "higher"}:
        return {"status": "INVALID_HYPOTHESIS", "independent_replicates": 0}
    unique = {}
    for row in rows:
        if not row.get("valid_design"):
            continue
        rep = row.get("replicate_id")
        if rep is not None and rep not in unique:
            unique[rep] = row
    if len(unique) < required:
        return {"status": "INCONCLUSIVE", "independent_replicates": len(unique), "required_replicates": required}
    effects = [float(r["candidate_minus_control"]) for r in unique.values()]
    lows, highs = [float(r["ci_low"]) for r in unique.values()], [float(r["ci_high"]) for r in unique.values()]
    threshold = float(hypothesis.get("practical_effect_threshold", 0))
    direction = hypothesis["expected_direction"]
    supported = all((hi < -threshold if direction == "lower" else lo > threshold) for lo, hi in zip(lows, highs))
    contradicted = all((lo > threshold if direction == "lower" else hi < -threshold) for lo, hi in zip(lows, highs))
    return {"status": "SUPPORTED" if supported else "CONTRADICTED" if contradicted else "INCONCLUSIVE",
            "independent_replicates": len(unique), "required_replicates": required,
            "mean_effect": sum(effects) / len(effects), "practical_effect_threshold": threshold}
