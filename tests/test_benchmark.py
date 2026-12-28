"""Scientific contracts for the independent comparison engine."""
import json
import numpy as np
import pytest

from research.data import load_task, load_selection_bundle, save_selection_bundle, verify_partition_indices
from research.evaluation import diagnose, interval, loss
from research.memory import similar_cases
from research.runner import run_selection_benchmark


def small(**updates):
    return {"datasets": ["wine"], "seeds": [7], "methods": ["original", "finetune", "taskmint_cold"],
            "trials": 2, "epochs": 3, "seconds": 8, "hidden": 8, "metric": "auto",
            "memory_warmup": False, **updates}


def selection_run(config, tmp_path):
    bundles = {}
    for name in config.get("datasets", ["wine"]):
        for seed in config.get("seeds", [7]):
            path = tmp_path / f"{name}-{seed}.npz"
            save_selection_bundle(load_task(name, seed).selection, path)
            bundles[(name, seed)] = path
    return run_selection_benchmark(config,
        lambda name, seed: load_selection_bundle(bundles[(name, seed)]))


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


def test_real_training_budget_and_identical_checkpoint_for_all_arms(tmp_path):
    report = selection_run(small(), tmp_path)
    rows = report["rows"]
    assert len({row["initial_checkpoint_sha256"] for row in rows}) == 1
    assert all(row["costs"]["epochs"] <= 6 for row in rows)
    assert all(row["costs"]["training_runs"] <= 2 for row in rows)
    original = next(row for row in rows if row["method"] == "original")
    assert original["costs"]["epochs"] == 0
    assert all(row["evaluation_status"] == "PENDING" for row in rows)
    assert all("test_loss" not in row and "test_metrics" not in row for row in rows)
    assert report["memory_cases"] and all("test_loss" not in case for case in report["memory_cases"])


def test_fixed_seed_reproduces_selection_and_candidate_artifacts(tmp_path):
    a, b = selection_run(small(), tmp_path), selection_run(small(), tmp_path)
    assert [r["artifact_sha256"] for r in a["rows"]] == [r["artifact_sha256"] for r in b["rows"]]
    assert [r["selected_params"] for r in a["rows"]] == [r["selected_params"] for r in b["rows"]]


def test_selection_runner_never_receives_or_emits_holdout_labels(tmp_path):
    shared = small(methods=["taskmint_cold", "random_search", "optuna"])
    first_task = load_task("wine", 7)
    second_task = load_task("wine", 7)
    second_task.test_y[:] = np.roll(second_task.test_y, 1)
    first, second = tmp_path / "first.npz", tmp_path / "second.npz"
    save_selection_bundle(first_task.selection, first)
    save_selection_bundle(second_task.selection, second)
    a = run_selection_benchmark(shared, lambda *_: load_selection_bundle(first))
    b = run_selection_benchmark(shared, lambda *_: load_selection_bundle(second))
    key = lambda report: [(r["method"], r["selected_params"], r["validation_loss"], r["artifact_sha256"]) for r in report["rows"]]
    assert key(a) == key(b)
    assert "test_y" not in json.dumps(a) and "test_loss" not in json.dumps(a)


def test_actual_optuna_and_all_ablations_have_equal_search_caps(tmp_path):
    report = selection_run(small(methods=["original", "finetune", "optuna", "taskmint_cold",
                                          "taskmint_full", "taskmint_no_targeting"]), tmp_path)
    assert len(report["rows"]) == 6
    assert len(next(r for r in report["rows"] if r["method"] == "optuna")["trials"]) == 2
    assert all(r["costs"]["epochs"] <= 6 for r in report["rows"])


def test_fair_random_taskmint_optuna_share_seeded_split_and_search_budget(tmp_path):
    report = selection_run(small(methods=["taskmint_cold", "random_search", "optuna"], trials=3, epochs=2), tmp_path)
    rows = {row["method"]: row for row in report["rows"]}
    assert set(rows) == {"taskmint_cold", "random_search", "optuna"}
    assert len({row["initial_checkpoint_sha256"] for row in rows.values()}) == 1
    assert all(row["costs"]["trial_cap"] == 3 for row in rows.values())
    assert all(row["costs"]["epoch_cap"] == 6 for row in rows.values())
    assert all(len(row["trials"]) == 3 for row in rows.values())
    assert len({json.dumps(t["params"], sort_keys=True) for t in rows["random_search"]["trials"]}) == 3
    assert "test" not in report["dataset_manifests"][0]


def test_invalid_configuration_fails_instead_of_silent_metric_substitution():
    with pytest.raises(ValueError):
        run_selection_benchmark(small(metric="mae"), lambda *_: None)


def test_warm_memory_uses_other_datasets_and_preserves_failures(tmp_path):
    report = selection_run(small(datasets=["wine", "breast_cancer"],
                                 methods=["taskmint_cold", "taskmint_full"], memory_warmup=True), tmp_path)
    assert len(report["donor_costs"]) == 2
    assert all(row["memory_matches"] > 0 for row in report["rows"] if row["method"] == "taskmint_full")
    assert all(row["memory_matches"] == 0 for row in report["rows"] if row["method"] == "taskmint_cold")
    assert all("success" in case and "cpu_seconds" in case for case in report["memory_cases"])
    assert len(similar_cases([{"dataset": "wine", "dataset_fingerprint": "relabeled", "task": "classification",
                              "params": {}, "validation_gain": 1}], "current", "classification", 13, 100,
                            "global_error", "wine")) == 0


def test_very_small_time_budget_is_honestly_marked_and_work_is_bounded(tmp_path):
    report = selection_run(small(methods=["optuna"], trials=12, epochs=100, seconds=.05), tmp_path)
    cost = report["rows"][0]["costs"]
    assert cost["epochs"] <= 1200 and cost["training_runs"] <= 12
    assert cost["budget_exhausted"]
    assert cost["cpu_seconds"] > 0 and cost["wall_seconds"] > 0


def test_exploratory_brain_covers_lr_families_without_extra_attempts(tmp_path):
    report = selection_run(small(methods=["taskmint_explore"], trials=4, epochs=2), tmp_path)
    row = report["rows"][0]
    assert [trial["params"]["lr"] for trial in row["trials"][:3]] == [.003, .015, .0005]
    assert len(row["trials"]) == 4 and row["costs"]["epochs"] <= 8
    assert all("coverage" in t["reason"] for t in row["trials"][:3])
    from research.runner import DEFAULT
    assert "taskmint_explore" not in DEFAULT["methods"]
