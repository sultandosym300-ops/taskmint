"""Validation-only experience retrieval, with complete target-dataset exclusion."""
import math

ALLOWED = {"dataset", "dataset_fingerprint", "task", "model_type", "features", "rows", "pattern",
           "initial_validation_loss", "hypothesis", "params", "validation_gain", "cpu_seconds",
           "wall_seconds", "epochs", "success", "seed", "method"}


def similar_cases(cases, fingerprint, task, features, rows, pattern, dataset=None):
    result = []
    for case in cases:
        if case.get("dataset_fingerprint") == fingerprint or case.get("task") != task:
            continue
        if dataset is not None and case.get("dataset") == dataset:
            continue
        if not isinstance(case.get("params"), dict) or not isinstance(case.get("validation_gain"), (float, int)):
            continue
        clean = {key: case[key] for key in ALLOWED if key in case}
        distance = abs(math.log(max(case.get("features", features), 1) / features))
        distance += abs(math.log(max(case.get("rows", rows), 1) / rows))
        distance += 0 if case.get("pattern") == pattern else .5
        clean["similarity"] = 1 / (1 + distance)
        result.append(clean)
    return sorted(result, key=lambda item: -item["similarity"])[:100]
