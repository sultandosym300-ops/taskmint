"""Blinded diagnosis, memory and controlled-repair contracts."""
import numpy as np

from repair3.data import make_case
from repair3.diagnosis import investigate
from repair3.memory import rank_actions
from repair3.runner import estimate_case_count, run_study


def config(**updates):
    return {"protocol": "repair3", "suite": "controlled", "datasets": ["wine"],
            "issues": ["class_imbalance"], "controlled_tasks": ["classification"], "families": ["linear"],
            "seeds": [3], "methods": ["original", "finetune", "repair3_cold", "repair3_full"],
            "trials": 3, "epochs": 3, "seconds": 5, "hidden": 8, "memory_warmup": False, "metric": "auto",
            "device": "cpu", **updates}


def test_case_ground_truth_is_outside_selection_and_imbalance_is_observed():
    case = make_case("class_imbalance", "classification", 3)
    assert not hasattr(case.observed, "truth") and not hasattr(case.observed, "test_y")
    assert "issue" not in case.observed.metadata
    from repair3.adapters import build
    data = case.observed.data
    model = build("linear", data.task, len(data.features), data.classes, 8, 3)
    model.fit_epoch(data.x, data.y)
    result = investigate(case.observed, model, 3)
    assert len(result["hypotheses"]) == 9
    imbalance = next(h for h in result["hypotheses"] if h["id"] == "class_imbalance")
    assert imbalance["confidence"] > .5
    assert all(h["alternatives"] for h in result["hypotheses"])
    assert all(h["causal_status"] != "proven" for h in result["hypotheses"])


def test_memory_changes_plan_but_excludes_same_source_and_test_fields():
    context = {"source_id": "new", "task": "classification", "metric": "log_loss", "classes": 2,
               "family": "linear", "features": 8, "rows": 100, "signals": {"label_noise": .6}}
    actions = [{"id": "regularize", "hypothesis": "overfitting", "base": 1., "cost": 1., "risk": .1},
               {"id": "robust", "hypothesis": "label_noise", "base": .9, "cost": 1., "risk": .1}]
    fixture = {"source_id": "other", "task": "classification", "metric": "log_loss", "classes": 2,
               "family": "linear", "features": 8, "rows": 100, "signals": {"label_noise": .6},
               "action": "robust", "validation_gain_fraction": .5, "cpu_seconds": .1,
               "case_id": "controlled-mechanism-fixture", "test_loss": -100}
    cold = rank_actions(actions, context, [], [])
    warm = rank_actions(actions, context, [fixture], [])
    assert cold[0]["id"] != warm[0]["id"]
    forbidden = {**fixture, "source_id": "new"}
    assert rank_actions(actions, context, [forbidden], [])[0]["id"] == cold[0]["id"]
    assert "test_loss" not in str(warm)
    assert rank_actions(actions, context, [{**fixture, "classes": 3}], [])[0]["id"] == cold[0]["id"]


def test_real_study_preserves_original_and_budget_and_memory_records():
    result = run_study(config())
    assert len(result["rows"]) == 4
    assert len({row["initial_checkpoint_sha256"] for row in result["rows"]}) == 1
    assert all(row["costs"]["training_runs"] <= 3 and row["costs"]["epochs"] <= 9 for row in result["rows"])
    assert result["controlled_diagnostic_scores"]
    assert result["memory_cases"] and all("test_loss" not in m for m in result["memory_cases"])
    assert all("supporting_experiments" in h for h in result["investigations"][0]["hypotheses"])


def test_test_labels_cannot_select_repair_or_diagnosis(monkeypatch):
    from repair3 import runner
    real = runner.make_case
    a = run_study(config())
    def permuted(*args, **kwargs):
        case = real(*args, **kwargs)
        case.test_y[:] = np.roll(case.test_y, 2)
        return case
    monkeypatch.setattr(runner, "make_case", permuted)
    b = run_study(config())
    assert [r["selected_action"] for r in a["rows"]] == [r["selected_action"] for r in b["rows"]]
    assert [r["validation_loss"] for r in a["rows"]] == [r["validation_loss"] for r in b["rows"]]


def test_case_count_matches_suites_and_classification_only_issue():
    assert estimate_case_count(config()) == 1
    assert estimate_case_count(config(suite="both", families=["mlp", "linear"], controlled_tasks=["regression", "classification"],
                                       issues=["label_noise", "class_imbalance"], datasets=["diabetes", "wine"], seeds=[1,2])) == 20
