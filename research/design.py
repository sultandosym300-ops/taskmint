"""Pre-registration validation for the deliberately small Phase 5 protocol surface."""
from __future__ import annotations

import hashlib
import json
from typing import Any

_FORBIDDEN = {"test", "test_loss", "test_score", "test_accuracy", "test_metric", "test_results", "test_x", "test_y"}
_METHODS = {"taskmint_cold", "random_search", "optuna", "original", "finetune"}
_TEMPLATES = {"paired_continuous_t_v1", "independent_continuous_welch_v1", "factorial_2x2_linear_v1"}
_DATASETS = {"wine", "diabetes", "breast_cancer"}


def _contains_forbidden(value: Any, path=""):
    found = []
    if isinstance(value, dict):
        for key, child in value.items():
            normalized = str(key).lower().replace("-", "_")
            if normalized in _FORBIDDEN or (normalized.startswith("test_") and normalized != "test_evaluation"):
                found.append(f"{path}.{key}".strip("."))
            found.extend(_contains_forbidden(child, f"{path}.{key}".strip(".")))
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            found.extend(_contains_forbidden(child, f"{path}[{index}]"))
    return found


def validate_protocol(protocol, snapshot_available=False, available_variance_evidence_ids=None):
    errors = []
    if not isinstance(protocol, dict):
        return {"valid": False, "errors": ["protocol must be an object"]}
    forbidden = _contains_forbidden(protocol)
    if forbidden:
        errors.append("test data/evaluation fields are forbidden in the planning protocol: " + ", ".join(forbidden))
    required = {"design_type", "datasets", "seeds", "methods", "baseline", "metric", "trials", "epochs", "seconds", "analysis", "max_retries", "dependencies", "test_evaluation"}
    missing = sorted(required - protocol.keys())
    if missing:
        errors.append("missing required fields: " + ", ".join(missing))
    if not protocol.get("baseline") or protocol.get("baseline") not in protocol.get("methods", []):
        errors.append("a supported baseline must be included in methods")
    methods = protocol.get("methods", [])
    if not isinstance(methods, list) or len(methods) < 2 or len(set(methods)) != len(methods) or set(methods) - _METHODS:
        errors.append("methods must contain at least two unique supported methods")
    deps = protocol.get("dependencies")
    if not isinstance(deps, list) or any(not isinstance(d, str) or not d for d in deps) or len(deps) != len(set(deps)):
        errors.append("dependencies must be a unique list of experiment IDs")
    if not isinstance(protocol.get("datasets"), list) or not protocol.get("datasets"):
        errors.append("datasets must be a non-empty list")
    elif set(protocol["datasets"]) - _DATASETS:
        errors.append("dataset is not in the local immutable allowlist")
    for field in ("source_manifest", "dataset_manifest"):
        if not isinstance(protocol.get(field), dict) or not protocol[field]:
            errors.append(f"{field} is required for reproducible execution")
    if protocol.get("metric") not in {"mae", "rmse", "log_loss", "error_rate"}:
        errors.append("metric must be explicit and supported")
    if not isinstance(protocol.get("seeds"), list) or len(protocol.get("seeds", [])) < 5 or len(set(protocol.get("seeds", []))) != len(protocol.get("seeds", [])):
        errors.append("confirmatory protocols require at least five unique predeclared seeds")
    analysis = protocol.get("analysis")
    if not isinstance(analysis, dict) or analysis.get("template") not in _TEMPLATES:
        errors.append("analysis must select a supported, predeclared analysis template")
    elif analysis.get("template") == "paired_continuous_t_v1":
        arms = {analysis.get("primary_arm"), analysis.get("control_arm")}
        if None in arms or not arms.issubset(set(methods)) or analysis.get("control_arm") != protocol.get("baseline"):
            errors.append("paired analysis arms must be methods and control_arm must equal baseline")
        if analysis.get("alpha") != .05:
            errors.append("paired_continuous_t_v1 fixes alpha at 0.05")
        if not isinstance(analysis.get("variance_evidence_id"), str) or not analysis["variance_evidence_id"].strip():
            errors.append("analysis requires a prior variance evidence reference")
        elif available_variance_evidence_ids is None or analysis["variance_evidence_id"] not in available_variance_evidence_ids:
            errors.append("variance evidence reference is not present in the verified session evidence ledger")
        if not isinstance(analysis.get("practical_effect_threshold"), (int, float)) or analysis.get("practical_effect_threshold", 0) <= 0:
            errors.append("analysis requires a positive practical effect threshold")
        if analysis.get("power_target", 0) < .8:
            errors.append("confirmatory analysis requires power_target >= 0.8")
        if not isinstance(analysis.get("family"), list) or not analysis["family"] or analysis.get("multiplicity") not in {"holm", "none_predeclared_single_comparison"}:
            errors.append("analysis requires a fixed comparison family and multiplicity policy")
        elif len(analysis["family"]) > 1 and analysis["multiplicity"] != "holm":
            errors.append("multiple confirmatory comparisons require predeclared Holm adjustment")
    if protocol.get("test_evaluation") != "sealed_once_after_freeze":
        errors.append("test evaluation must be sealed once after protocol and candidate freeze")
    if not snapshot_available:
        errors.append("replayable source snapshot is unavailable")
    for key in ("trials", "epochs", "max_retries"):
        if type(protocol.get(key)) is not int or protocol[key] < 0:
            errors.append(f"{key} must be a non-negative integer")
    seconds = protocol.get("seconds")
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or seconds <= 0:
        errors.append("seconds must be positive")
    canonical = json.dumps(protocol, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return {"valid": not errors, "errors": errors, "protocol_sha256": hashlib.sha256(canonical.encode()).hexdigest()}
