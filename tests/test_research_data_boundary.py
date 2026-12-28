import json

import numpy as np
import pytest

from research.data import load_task, load_selection_bundle, save_selection_bundle


def test_selection_bundle_roundtrip_has_only_permitted_data(tmp_path):
    task = load_task("wine", 7)
    bundle = tmp_path / "selection.npz"
    save_selection_bundle(task.selection, bundle)
    loaded = load_selection_bundle(bundle)
    with np.load(bundle, allow_pickle=False) as archive:
        assert set(archive.files) == {"x", "y", "calibration_x", "calibration_y",
                                      "validation_x", "validation_y", "metadata"}
        metadata = json.loads(str(archive["metadata"].item()))
    assert np.array_equal(loaded.x, task.selection.x)
    assert np.array_equal(loaded.validation_y, task.selection.validation_y)
    assert loaded.fingerprint == task.selection.fingerprint
    assert not any("test" in key.lower() or "holdout" in key.lower() for key in metadata)


def test_selection_bundle_loader_rejects_holdout_fields(tmp_path):
    path = tmp_path / "forged.npz"
    np.savez(path, x=np.ones((2, 1)), y=np.ones(2), calibration_x=np.ones((1, 1)),
             calibration_y=np.ones(1), validation_x=np.ones((1, 1)), validation_y=np.ones(1),
             metadata=np.asarray("{}"), test_y=np.asarray([99.]))
    with pytest.raises(ValueError, match="unexpected fields"):
        load_selection_bundle(path)


def test_selection_runner_freezes_candidates_without_holdout_fields(tmp_path, monkeypatch):
    from research import runner

    task = load_task("wine", 7)
    bundle = tmp_path / "selection.npz"
    save_selection_bundle(task.selection, bundle)
    monkeypatch.setattr(runner, "load_task", lambda *_: (_ for _ in ()).throw(AssertionError("full task loader used")))
    config = {"datasets": ["wine"], "seeds": [7], "methods": ["original", "finetune"],
              "trials": 1, "epochs": 2, "seconds": 1., "hidden": 8, "metric": "auto",
              "memory_warmup": False}
    result = runner.run_selection_benchmark(config,
        lambda name, seed: load_selection_bundle(bundle), memory=[])
    assert result["status"] == "SELECTION_COMPLETE"
    assert len(result["rows"]) == 2
    assert all(row["evaluation_status"] == "PENDING" for row in result["rows"])
    assert all(len(row["artifact_sha256"]) == 64 and row["checkpoint"]["format"] == "taskmint.benchmark-mlp/1"
               for row in result["rows"])
    serialized = json.dumps(result, sort_keys=True)
    assert '"test_loss"' not in serialized and '"test_metrics"' not in serialized
    assert '"test_x"' not in serialized and '"test_y"' not in serialized


def test_worker_selection_entrypoint_reads_only_specified_selection_bundle(tmp_path):
    from workers.benchmark import run_selection

    task = load_task("wine", 7)
    save_selection_bundle(task.selection, tmp_path / "wine-7.npz")
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"config": {"datasets": ["wine"], "seeds": [7],
                                "methods": ["original", "finetune"], "trials": 1,
                                "epochs": 2, "seconds": 1., "hidden": 8, "metric": "auto",
                                "memory_warmup": False}, "memory": []}), encoding="utf-8")
    result_path, events_path = tmp_path / "output.json", tmp_path / "events.ndjson"
    report = run_selection(spec, result_path, events_path)
    stored = json.loads(result_path.read_text(encoding="utf-8"))
    assert report["status"] == stored["status"] == "SELECTION_COMPLETE"
    assert all(row["evaluation_status"] == "PENDING" for row in stored["rows"])
    assert all("test_loss" not in row and "test_metrics" not in row for row in stored["rows"])
    assert events_path.is_file()
