"""Measure local SQLite read, SHA verification, and integrity-audit overhead.

Uses a fresh temporary database and deterministic payloads; never opens the
user's configured TaskMint database. Values are descriptive for this machine.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import sys
import tempfile
import time
import tracemalloc

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.storage_integrity import audit_storage
from backend.store import Store


def quantiles(samples):
    ordered = sorted(samples)
    return {"mean_ms": statistics.mean(samples) * 1000,
            "median_ms": statistics.median(samples) * 1000,
            "p95_ms": ordered[min(len(ordered) - 1, round(.95 * (len(ordered) - 1)))] * 1000}


def measure(artifact_count=16, payload_bytes=262144, samples=12):
    if not 1 <= artifact_count <= 64 or not 4096 <= payload_bytes <= 4_194_304 or not 5 <= samples <= 100:
        raise ValueError("Measurement bounds are artifact_count 1–64, payload_bytes 4KiB–4MiB, samples 5–100")
    payload = bytes((index * 31 + 7) % 256 for index in range(payload_bytes))
    with tempfile.TemporaryDirectory(prefix="taskmint-storage-measure-") as directory:
        database = Path(directory) / "measurement.sqlite3"
        store = Store(database)
        store.setup()
        for index in range(artifact_count):
            store.artifact("benchmark", f"fixture-{index}", payload, {"fixture": True, "index": index})

        def read_payloads(hash_payload=False):
            import sqlite3
            db = sqlite3.connect(f"file:{database.as_posix()}?mode=ro", uri=True)
            try:
                rows = db.execute("SELECT payload,sha FROM artifacts ORDER BY id").fetchall()
                for content, expected in rows:
                    if hash_payload and hashlib.sha256(content).hexdigest() != expected:
                        raise AssertionError("Measurement fixture changed")
                return len(rows)
            finally:
                db.close()

        # Warm caches and imports before timing. The storage checker has no
        # mutation path; every call reads the same temporary DB snapshot.
        read_payloads()
        read_payloads(True)
        audit_storage(database)
        baseline, verified, audit = [], [], []
        tracemalloc.start()
        for _ in range(samples):
            started = time.perf_counter(); read_payloads(False); baseline.append(time.perf_counter() - started)
            started = time.perf_counter(); read_payloads(True); verified.append(time.perf_counter() - started)
            started = time.perf_counter(); report = audit_storage(database); audit.append(time.perf_counter() - started)
            if report["status"] != "consistent":
                raise AssertionError("Temporary storage fixture failed its own integrity audit")
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        return {"protocol": "taskmint.storage-overhead/1", "environment": {
                    "python": sys.version.split()[0], "platform": platform.platform(),
                    "pid": os.getpid()},
                "fixture": {"database": "temporary isolated SQLite DB", "artifact_count": artifact_count,
                            "payload_bytes_each": payload_bytes, "total_payload_bytes": artifact_count * payload_bytes,
                            "samples": samples, "warmup_runs": 1},
                "operations": {"sqlite_read_only_no_hash": quantiles(baseline),
                               "sqlite_read_only_plus_sha256": quantiles(verified),
                               "full_read_only_storage_audit": quantiles(audit)},
                "derived": {"sha256_added_median_ms": quantiles(verified)["median_ms"] - quantiles(baseline)["median_ms"],
                            "audit_vs_read_median_ratio": quantiles(audit)["median_ms"] / max(quantiles(baseline)["median_ms"], 1e-9),
                            "python_tracemalloc_peak_bytes": peak},
                "limitations": ["Warm local temporary SQLite workload only; not a power-loss or filesystem durability test.",
                                "RSS and native SQLite allocations are not fully represented by tracemalloc.",
                                "Filesystem, device cache, antivirus and machine load affect timings.",
                                "This measures read/hash/audit overhead, not checkpoint write or full recovery latency."]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("examples/phase3-storage/overhead.json"))
    args = parser.parse_args()
    result = measure()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"path": str(args.out), **result["operations"], **result["derived"]}, indent=2))


if __name__ == "__main__":
    main()
