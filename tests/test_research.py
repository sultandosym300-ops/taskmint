import json

import numpy as np
import pytest

from adapters.tabular import Model, read_dataset, prepare
from backend.demo import synthetic
from experiments.pipeline import research
from ml.metrics import losses, diagnostic, plan
from verifiers.proof import evaluate
from worlds.lab import episode, transfer


@pytest.mark.parametrize("task", ["regression", "classification"])
def test_complete_cycle_and_checkpoint(tmp_path, task):
    model, csv = synthetic(task)
    data = read_dataset(csv, Model.model_validate_json(model))
    snapshots = []
    report = research(Model.model_validate_json(model), data, {"trials": 3, "epochs": 32,
                      "metric": "mae" if task == "regression" else "log_loss",
                      "tolerance": .07, "seconds": 45, "seed": 42}, [], snapshots.append)
    assert report["proof"]["accepted"], report["proof"]
    candidate = Model.model_validate_json(json.dumps(report["candidate"]))
    assert np.isfinite(candidate.predict(data.x)).all()
    assert report["proof"]["candidate"] < report["proof"]["baseline"]
    assert [trial["state"] for trial in report["trials"]] == ["complete"] * 3
    assert any(event["type"] == "epoch" for event in snapshots)


def test_model_validation():
    model, csv = synthetic("regression")
    valid = Model.model_validate_json(model)
    assert len(valid.predict(read_dataset(csv, valid).x)) == 900
    with pytest.raises(ValueError):
        Model.model_validate_json(model.replace(b'"task": "regression"', b'"task": "remote"'))
    with pytest.raises(ValueError):
        Model.model_validate_json('{"pickle":"payload"}')


def test_splits_isolate_duplicate_features_and_fit_transforms_on_train():
    model, csv = synthetic("regression")
    rows = csv.splitlines()
    csv += rows[1] + b"\n"
    data = read_dataset(csv, Model.model_validate_json(model))
    train, val, test = data.split()
    assert set(train).isdisjoint(val) and set(train).isdisjoint(test) and set(val).isdisjoint(test)
    assert len(train) + len(val) + len(test) == len(data.x)
    assert any({0, len(data.x)-1}.issubset(set(part)) for part in (train, val, test))
    mean, scale = prepare(data.x[train])
    np.testing.assert_allclose(mean, data.x[train].mean(axis=0))
    assert (scale > 0).all()


def test_metrics_diagnosis_and_memory_order():
    assert losses(np.array([2., 3.]), np.array([0., 4.]), "mae").tolist() == [2., 1.]
    y = np.zeros(80)
    p = np.repeat([0., 10.], 40)
    detail = diagnostic(y, p, np.repeat(["a", "b"], 40), "mae")
    assert detail["slices"][0]["group"] == "b"
    assert detail["slices"][0]["adjusted_p"] < .05
    methods = plan("regression", detail, [{"task": "regression", "metric": "mae",
                    "pattern": "slice_gap", "method": "regularized", "validation_gain": 5}], "mae")
    assert methods[0]["id"] == "regularized"


def test_proof_rejects_regression():
    model_json, csv = synthetic("regression")
    model = Model.model_validate_json(model_json)
    data = read_dataset(csv, model)
    test = data.split()[2]
    bad = model.model_copy(update={"target_mean": 10000.})
    proof = evaluate(model, bad, data.partition(test), "mae", .05, 42)
    assert not proof["accepted"]
    assert proof["gain"] < 0


def test_world_guards_and_cross_domain_comparison():
    failed = episode("shop", ["select:premium", "commit"])
    assert not failed["passed"]
    assert any(not event["allowed"] for event in failed["trace"])
    assert episode("shop", ["inspect", "select:standard", "commit"])["passed"]
    check = transfer(77)
    assert check["domains"]["dispatch"]["after"] > check["domains"]["dispatch"]["before"]


def test_csv_rejects_bad_values_and_missing_columns():
    model, csv = synthetic("regression")
    model = Model.model_validate_json(model)
    with pytest.raises(ValueError, match="header"):
        read_dataset(csv.replace(b"length", b"junk", 1), model)
    with pytest.raises(ValueError, match="finite"):
        read_dataset(csv.replace(csv.splitlines()[1].split(b",")[0], b"nan", 1), model)


def test_test_labels_do_not_influence_candidate_training_or_selection():
    from dataclasses import replace

    model_json, csv = synthetic("regression")
    model = Model.model_validate_json(model_json)
    data = read_dataset(csv, model)
    test = data.split()[2]
    replaced_y = data.y.copy()
    replaced_y[test] += 10000
    changed = replace(data, y=replaced_y)
    settings = {"trials": 2, "epochs": 10, "metric": "mae",
                "tolerance": .07, "seconds": 30, "seed": 42}
    original = research(model, data, settings, [], lambda _: None)
    altered = research(model, changed, settings, [], lambda _: None)
    assert original["chosen_method"] == altered["chosen_method"]
    assert [row["validation_loss"] for row in original["trials"]] == [
        row["validation_loss"] for row in altered["trials"]
    ]
    assert original["diagnostics"] == altered["diagnostics"]


def test_training_obeys_deadline():
    from time import monotonic

    from experiments.pipeline import train_candidate

    raw, csv = synthetic("regression")
    model = Model.model_validate_json(raw)
    data = read_dataset(csv, model)
    train, val, _ = data.split()
    settings = {"epochs": 10, "metric": "mae", "seed": 42}
    method = plan("regression", {"pattern": "global_error"}, [], "mae")[0]
    with pytest.raises(TimeoutError, match="budget"):
        train_candidate(model, data.partition(train), data.partition(val), method, settings,
                        lambda _: None, lambda *_: None, monotonic() - 1)
