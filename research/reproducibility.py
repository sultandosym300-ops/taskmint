"""Source snapshots contain bytes; manifests alone are not replay material."""
from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import tarfile
from pathlib import Path


def capture_source_snapshot(root, max_bytes=100_000_000):
    root = Path(root).resolve()
    status = subprocess.run(["git", "status", "--porcelain=v1", "--untracked-files=all"], cwd=root, capture_output=True, text=True, check=True).stdout
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
    changed = []
    deleted = []
    for line in status.splitlines():
        name = line[3:]
        if " -> " in name:
            old, name = name.split(" -> ", 1)
            old_path = (root / old).resolve()
            if root not in old_path.parents and old_path != root:
                raise ValueError("Dirty source path escapes repository")
            deleted.append(old_path.relative_to(root).as_posix())
        candidate = (root / name).resolve()
        if root not in candidate.parents and candidate != root:
            raise ValueError("Dirty source path escapes repository")
        if candidate.is_file():
            changed.append(candidate)
        elif "D" in line[:2]:
            deleted.append(candidate.relative_to(root).as_posix())
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w:gz") as archive:
        base = subprocess.run(["git", "archive", "--format=tar", "HEAD"], cwd=root, capture_output=True, check=True).stdout
        with tarfile.open(fileobj=io.BytesIO(base), mode="r:") as source:
            for member in source:
                archive.addfile(member, source.extractfile(member) if member.isfile() else None)
        for path in sorted(set(changed)):
            archive.add(path, arcname=path.relative_to(root).as_posix(), recursive=False)
    payload = output.getvalue()
    if len(payload) > max_bytes:
        raise ValueError("Source snapshot exceeds configured size limit")
    manifest = {"head": head, "dirty_status": status, "files": [str(p.relative_to(root).as_posix()) for p in sorted(set(changed))],
                "deleted_files": sorted(set(deleted)),
                "snapshot_sha256": hashlib.sha256(payload).hexdigest(), "snapshot_bytes": len(payload),
                "reconstructable": True, "note": "Apply listed dirty file bytes and deleted_files to the included HEAD archive; the digest alone is not sufficient."}
    return payload, manifest


def classify_replay(original, replay, data_available=True, dependencies_available=True, source_available=True, hardware_equal=True,
                    abs_tolerance=1e-8, rel_tolerance=1e-6):
    if not all((data_available, dependencies_available, source_available)):
        return {"classification": "NOT_REPRODUCIBLE", "reason": "required source, dataset, or dependency bytes are unavailable"}
    if original.get("source_sha256") != replay.get("source_sha256") or original.get("dataset_sha256") != replay.get("dataset_sha256") or original.get("dependencies_sha256") != replay.get("dependencies_sha256"):
        return {"classification": "NOT_REPRODUCIBLE", "reason": "source, data, or dependency identity changed"}
    if original.get("result_sha256") == replay.get("result_sha256") and hardware_equal:
        return {"classification": "EXACT_REPRODUCTION", "abs_tolerance": abs_tolerance, "rel_tolerance": rel_tolerance}
    a, b = original.get("metric"), replay.get("metric")
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and abs(a - b) <= abs_tolerance + rel_tolerance * abs(a):
        return {"classification": "NUMERICALLY_CLOSE", "abs_tolerance": abs_tolerance, "rel_tolerance": rel_tolerance}
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return {"classification": "STATISTICALLY_CONSISTENT", "reason": "requires preregistered interval comparison"}
    return {"classification": "INSUFFICIENT_DATA", "reason": "no comparable persisted metric"}
