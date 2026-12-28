"""Fail-closed hypothesis status checks over raw caller-provided rows."""


def evaluate_hypothesis_status(hypothesis, rows):
    if not isinstance(hypothesis, dict) or not isinstance(rows, (list, tuple)):
        return {"status": "INVALID_HYPOTHESIS", "independent_replicates": 0}
    required_value = hypothesis.get("required_replicates", 5)
    if isinstance(required_value, bool) or not isinstance(required_value, int):
        return {"status": "INVALID_HYPOTHESIS", "independent_replicates": 0}
    required = required_value
    if required < 5 or hypothesis.get("expected_direction") not in {"lower", "higher"}:
        return {"status": "INVALID_HYPOTHESIS", "independent_replicates": 0}
    unique = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        rep = row.get("replicate_id")
        if isinstance(rep, str) and rep:
            unique.add(rep)
    count = len(unique)
    if count < required:
        return {"status": "INCONCLUSIVE", "independent_replicates": count, "required_replicates": required,
                "reason": "The required number of distinct replicate identifiers was not supplied."}
    return {"status": "INSUFFICIENT_DATA", "independent_replicates": count, "required_replicates": required,
            "reason": "Raw caller-provided rows cannot establish a scientific conclusion; use a validated persisted analysis."}
