"""Calibration bins and unavailable AUC must remain complete and JSON safe."""
import json
import warnings

import numpy as np
import pytest

from research.evaluation import diagnose


def test_calibration_includes_exact_decimal_boundary_once():
    result = diagnose(np.array([1]), np.array([[.4, .6]]), "classification")
    assert result["calibration_ece"] == pytest.approx(.4)
    assert sum(part["rows"] for part in result["calibration_bins"]) == 1


def test_calibration_accounts_for_all_rows_at_edges_including_one():
    prediction = np.array([[.4, .6], [.3, .7], [.1, .9], [0., 1.], [.5, .5]])
    result = diagnose(np.array([1, 0, 1, 0, 1]), prediction, "classification")
    assert sum(part["rows"] for part in result["calibration_bins"]) == len(prediction)
    assert len({part["low"] for part in result["calibration_bins"]}) == len(result["calibration_bins"])


def test_single_class_auc_is_unavailable_and_report_is_json_safe():
    with warnings.catch_warnings(record=True) as seen:
        result = diagnose(np.array([1, 1]), np.array([[.4, .6], [.2, .8]]), "classification")
    assert result["roc_auc"] is None
    assert not seen
    json.dumps(result, allow_nan=False)
