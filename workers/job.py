"""Child process entry point. Uploaded artifacts are parsed only as bounded data."""
import sys

from adapters.tabular import Model, read_dataset
from backend.store import Store
from experiments.pipeline import research


def execute(store, ident):
    run = store.run(ident)
    store = store.scoped(run["owner"])
    model_row = store.get_artifact(run["model"], "model")
    dataset_row = store.get_artifact(run["dataset"], "dataset")
    model = Model.model_validate_json(model_row["payload"])
    data = read_dataset(dataset_row["payload"], model)
    fingerprint = run["fingerprint"]
    synthetic = dataset_row["metadata"]["synthetic"]
    keys = data.holdout_keys if not synthetic else []
    prior = store.memory(exclude=fingerprint)
    methods, outcomes = {}, {}
    pattern = ""

    def record(event):
        nonlocal pattern
        entry = None
        if event["type"] == "diagnostics":
            pattern = event["diagnostics"]["pattern"]
            methods.update({method["id"]: method["reason"] for method in event["plan"]})
        elif event["type"] == "trial_complete":
            method = event["method"]
            entry = {"run": ident, "fingerprint": fingerprint, "task": model.task, "model_type": model.version,
                     "synthetic": synthetic, "pattern": pattern, "metric": run["config"]["metric"],
                     "method": method, "validation_gain": event["validation_gain"], "hypothesis": methods[method],
                     "seconds": event["wall_seconds"], "cpu_seconds": event["cpu_seconds"], "epochs": event["epochs"],
                     "test_gain": None, "confidence": None, "regressions": None, "result": "validation only"}
            outcomes[method] = entry
        store.emit(ident, event, fingerprint, synthetic, keys, entry)

    report = research(model, data, run["config"], prior, record,
                      lambda method, candidate: store.checkpoint(ident, method, candidate))
    report.update({"model_sha256": model_row["sha"], "dataset_sha256": dataset_row["sha"],
                   "synthetic": synthetic, "split_version": "sha256-features-v1", "algorithm_version": "1.0"})
    proof = report["proof"]
    selected = outcomes[report["chosen_method"]]
    selected.update({"test_gain": proof["gain"], "confidence": proof["interval"],
                     "regressions": sum(group["regression"] for group in proof["groups"]),
                     "result": "verified" if proof["accepted"] else "unconfirmed"})
    store.finish(ident, report, [selected])


if __name__ == "__main__":
    store, ident = Store(sys.argv[1]), sys.argv[2]
    try:
        execute(store, ident)
    except InterruptedError:
        pass
    except TimeoutError as err:
        store.transition(ident, "failed", str(err))
    except Exception:
        store.transition(ident, "failed", "The worker could not run this experiment. Check model and dataset compatibility.")
        raise
