"""Reproduce the demo using the same process and SQLite paths as Studio."""
import argparse
import json
from pathlib import Path
from time import monotonic, sleep

from adapters.tabular import Model
from backend.demo import synthetic
from backend.main import dataset_meta, model_meta
from backend.store import Store
from ml.metrics import METRICS
from workers.supervisor import Supervisor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=tuple(METRICS), default="regression")
    parser.add_argument("--db", type=Path, default=Path("data/reproduction.sqlite3"))
    parser.add_argument("--out", type=Path, help="Directory for reproducible inputs, report and verified checkpoint")
    args = parser.parse_args()
    store = Store(args.db)
    supervisor = Supervisor(store)
    supervisor.start()
    try:
        raw, csv = synthetic(args.task)
        model = Model.model_validate_json(raw)
        model_row = store.artifact("model", f"Synthetic {args.task} baseline", raw, model_meta(model, True))
        data_row = store.artifact("dataset", f"Synthetic {args.task} dataset", csv, dataset_meta(csv, model, True))
        queued = store.create_run(model_row, data_row, {"metric": METRICS[args.task][0], "trials": 3,
                                                       "epochs": 32, "seed": 42, "seconds": 45, "tolerance": .07})
        deadline = monotonic() + 60
        while monotonic() < deadline:
            run = store.run(queued["id"])
            if run["state"] not in ("queued", "running"):
                break
            sleep(.2)
        report = run["report"]
        if report is None:
            raise SystemExit(run["error"] or "Experiment failed to complete")
        print(json.dumps({"run": run["id"], "synthetic": True, "split": report["split"],
                          "method": report["chosen_method"], "proof": report["proof"],
                          "wall_seconds": report["wall_seconds"], "cpu_seconds": report["cpu_seconds"]}, indent=2))
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / "baseline.json").write_bytes(raw)
            (args.out / "dataset.csv").write_bytes(csv)
            (args.out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            if report["download_available"]:
                (args.out / "verified.json").write_text(json.dumps(store.candidate(run["id"]), indent=2), encoding="utf-8")
    finally:
        supervisor.close()


if __name__ == "__main__":
    main()
