"""Restricted selection-worker entrypoint.

This process reads only a controller-prepared selection bundle. It has no
database handle, evaluator credential, holdout loader, or evaluation code path.
The trusted supervisor owns result verification and persistence.
"""
import json
import os
import sys
from pathlib import Path

from research.data import load_selection_bundle
from research.runner import run_selection_benchmark


def _reject_test_fields(value):
    if isinstance(value, dict):
        for key, item in value.items():
            normalized = str(key).lower()
            if normalized in {"test", "test_x", "test_y", "test_loss", "test_metrics",
                              "test_predictions", "holdout", "holdout_x", "holdout_y"}:
                raise ValueError("Selection worker output contains a forbidden evaluation field")
            _reject_test_fields(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _reject_test_fields(item)


def run_selection(spec_path, result_path, events_path):
    spec_path, result_path, events_path = Path(spec_path), Path(result_path), Path(events_path)
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    if set(spec) != {"config", "memory"}:
        raise ValueError("Selection job specification has missing or unexpected fields")
    bundle_root = spec_path.parent

    def load_selection(name, seed):
        path = bundle_root / f"{name}-{int(seed)}.npz"
        if not path.is_file() or path.resolve().parent != bundle_root.resolve():
            raise ValueError("Controller-prepared selection bundle is missing")
        return load_selection_bundle(path)

    events_path.parent.mkdir(parents=True, exist_ok=True)

    def emit(event):
        _reject_test_fields(event)
        with events_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
            stream.flush()

    report = run_selection_benchmark(spec["config"], load_selection,
                                     memory=spec["memory"], emit=emit)
    _reject_test_fields(report)
    encoded = json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    temporary = result_path.with_name(result_path.name + ".incoming")
    temporary.write_bytes(encoded)
    os.replace(temporary, result_path)
    return report


def main():
    if len(sys.argv) != 5 or sys.argv[1] != "--selection":
        raise SystemExit("Legacy benchmark execution is disabled; use the restricted --selection entrypoint")
    run_selection(sys.argv[2], sys.argv[3], sys.argv[4])


if __name__ == "__main__":
    main()
