"""Scientific contracts for the independent comparison engine."""
import json
import numpy as np
import pytest

from research.data import load_task, verify_partition_indices
from research.evaluation import diagnose, interval, loss
from research.memory import similar_cases
from research.runner import run_benchmark


def small(**updates):
    return {"datasets": ["wine"], "seeds": [7], "methods": ["original", "finetune", "taskmint_cold"],
            "trials": 2, "epochs": 3, "seconds": 8, "hidden": 8, "metric": "auto",
            "memory_warmup": False, **updates}


def test_real_data_split_is_disjoint_and_preprocessing_uses_training_only():
    task = load_task("wine", 7)
    pieces = [set(task.manifest[part]) for part in ("train", "calibration", "validation", "test")]
    assert all(not a & b for i, a in enumerate(pieces) for b in pieces[i + 1:])
    assert np.allclose(task.selection.x.mean(axis=0), 0, atol=1e-12)
    assert task.manifest["synthetic"] is False
    assert task.selection.classes == 3
    assert not hasattr(task.selection, "test_y")
    assert task.manifest["partition_rows"] == {part: len(task.manifest[part]) for part in
                                                 ("train", "calibration", "validation", "test")}
    assert set(task.manifest["partition_index_sha256"]) == {"train", "calibration", "validation", "test"}


@pytest.mark.parametrize("partitions", [
    {"train": [0, 1], "calibration": [1], "validation": [2], "test": [3]},
    {"train": [0, 0], "calibration": [1], "validation": [2], "test": [3]},
    {"train": [0, 1], "calibration": [], "validation": [2], "test": [3]},
    {"train": [0, 1], "calibration": [2], "validation": [3], "test": [4]},
])
def test_partition_integrity_rejects_overlap_omission_duplicate_empty_and_out_of_range(partitions):
    with pytest.raises(ValueError):
        verify_partition_indices(partitions, 4)


def test_partition_integrity_accepts_exact_cover_and_returns_normalized_indices():
    verified = verify_partition_indices({"train": [0, 1], "calibration": [2],
                                         "validation": [3], "test": [4]}, 5)
    assert list(verified) == ["train", "calibration", "validation", "test"]
    assert sum(map(len, verified.values())) == 5


def test_multiclass_and_regression_metrics_are_real():
    d = diagnose(np.array([0, 1, 2]), np.eye(3) * .98 + .02 / 3, "classification")
    assert d["accuracy"] == 1 and d["f1"] == 1 and len(d["confusion_matrix"]) == 3
    r = diagnose(np.array([1., 2., 3.]), np.array([1., 2., 3.]), "regression")
    assert r["mae"] == 0 and r["r2"] == 1
    assert interval([1, 1, 1], 4)["low"] == 1
    assert loss(np.array([1., 3.]), np.array([2., 5.]), "rmse") == pytest.approx(np.sqrt(2.5))


def test_memory_never_recommends_same_dataset_or_test_outcomes():
    cases = [{"dataset_fingerprint": "same", "task": "classification", "params": {"lr": .01},
              "validation_gain": 9, "test_loss": 0},
             {"dataset_fingerprint": "other", "task": "classification", "params": {"lr": .001},
              "validation_gain": -.1, "features": 12, "rows": 100, "pattern": "global_error"}]
    selected = similar_cases(cases, "same", "classification", 13, 120, "global_error")
    assert len(selected) == 1 and selected[0]["dataset_fingerprint"] == "other"
    assert "test_loss" not in selected[0]


def test_real_training_budget_and_identical_checkpoint_for_all_arms():
    report = run_benchmark(small())
    rows = report["rows"]
    assert len({row["initial_checkpoint_sha256"] for row in rows}) == 1
    assert all(row["costs"]["epochs"] <= 6 for row in rows)
    assert all(row["costs"]["training_runs"] <= 2 for row in rows)
    original = next(row for row in rows if row["method"] == "original")
    assert original["costs"]["epochs"] == 0
    assert any(row["test_loss"] != original["test_loss"] for row in rows if row is not original)
    assert report["memory_cases"] and all("test_loss" not in case for case in report["memory_cases"])


def test_fixed_seed_reproduces_selection_and_test_loss():
    a, b = run_benchmark(small()), run_benchmark(small())
    assert [r["test_loss"] for r in a["rows"]] == [r["test_loss"] for r in b["rows"]]
    assert [r["selected_params"] for r in a["rows"]] == [r["selected_params"] for r in b["rows"]]


def test_test_label_changes_cannot_change_selected_experiments(monkeypatch):
    from research import runner
    real = runner.load_task
    shared = small(methods=["taskmint_cold", "random_search", "optuna"])
    a = run_benchmark(shared)
    def changed(name, seed):
        task = real(name, seed)
        task.test_y[:] = np.roll(task.test_y, 1)
        return task
    monkeypatch.setattr(runner, "load_task", changed)
    b = run_benchmark(shared)
    key = lambda report: [(r["method"], r["selected_params"], r["validation_loss"]) for r in report["rows"]]
    assert key(a) == key(b)
    assert [r["test_loss"] for r in a["rows"]] != [r["test_loss"] for r in b["rows"]]


def test_actual_optuna_and_all_ablations_have_equal_search_caps():
    report = run_benchmark(small(methods=["original", "finetune", "optuna", "taskmint_cold",
                                          "taskmint_full", "taskmint_no_targeting"]))
    assert len(report["rows"]) == 6
    assert len(next(r for r in report["rows"] if r["method"] == "optuna")["trials"]) == 2
    assert all(r["costs"]["epochs"] <= 6 for r in report["rows"])


def test_fair_random_taskmint_optuna_share_seeded_split_and_search_budget():
    report = run_benchmark(small(methods=["taskmint_cold", "random_search", "optuna"], trials=3, epochs=2))
    rows = {row["method"]: row for row in report["rows"]}
    assert set(rows) == {"taskmint_cold", "random_search", "optuna"}
    assert len({row["initial_checkpoint_sha256"] for row in rows.values()}) == 1
    assert all(row["costs"]["trial_cap"] == 3 for row in rows.values())
    assert all(row["costs"]["epoch_cap"] == 6 for row in rows.values())
    assert all(len(row["trials"]) == 3 for row in rows.values())
    assert len({json.dumps(t["params"], sort_keys=True) for t in rows["random_search"]["trials"]}) == 3
    assert len({tuple(report["dataset_manifests"][0][part]) for part in ("train", "calibration", "validation", "test")}) == 4


def test_invalid_configuration_fails_instead_of_silent_metric_substitution():
    with pytest.raises(ValueError):
        run_benchmark(small(metric="mae"))


def test_warm_memory_uses_other_datasets_and_preserves_failures():
    report = run_benchmark(small(datasets=["wine", "breast_cancer"],
                                 methods=["taskmint_cold", "taskmint_full"], memory_warmup=True))
    assert len(report["donor_costs"]) == 2
    assert all(d["test_evaluations"] == 0 for d in report["donor_costs"])
    assert all(row["memory_matches"] > 0 for row in report["rows"] if row["method"] == "taskmint_full")
    assert all(row["memory_matches"] == 0 for row in report["rows"] if row["method"] == "taskmint_cold")
    assert all("success" in case and "cpu_seconds" in case for case in report["memory_cases"])
    assert len(similar_cases([{"dataset": "wine", "dataset_fingerprint": "relabeled", "task": "classification",
                              "params": {}, "validation_gain": 1}], "current", "classification", 13, 100,
                            "global_error", "wine")) == 0


def test_very_small_time_budget_is_honestly_marked_and_work_is_bounded():
    report = run_benchmark(small(methods=["optuna"], trials=12, epochs=100, seconds=.05))
    cost = report["rows"][0]["costs"]
    assert cost["epochs"] <= 1200 and cost["training_runs"] <= 12
    assert cost["budget_exhausted"]
    assert cost["cpu_seconds"] > 0 and cost["wall_seconds"] > 0


def test_exploratory_brain_covers_lr_families_without_extra_attempts():
    report = run_benchmark(small(methods=["taskmint_explore"], trials=4, epochs=2))
    row = report["rows"][0]
    assert [trial["params"]["lr"] for trial in row["trials"][:3]] == [.003, .015, .0005]
    assert len(row["trials"]) == 4 and row["costs"]["epochs"] <= 8
    assert all("coverage" in t["reason"] for t in row["trials"][:3])
    from research.runner import DEFAULT
    assert "taskmint_explore" not in DEFAULT["methods"]
