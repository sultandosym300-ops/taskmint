"""Read-only integrity inventory for TaskMint's SQLite and world artifacts.

The report is diagnostic only. This module never repairs, quarantines, or deletes
data, so operators can preserve the evidence before choosing a recovery action.
"""
import hashlib
import json
import sqlite3
from pathlib import Path


RUN_STATES = {"queued", "running", "completed", "failed", "cancelled", "paused", "interrupted"}


def _tables(db):
    return {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def _json(value, default):
    try:
        return json.loads(value) if value is not None else default
    except (TypeError, json.JSONDecodeError):
        return None


def audit_storage(database, world_root=None):
    """Return a deterministic, non-mutating integrity report for a TaskMint DB.

    Checks SQLite integrity, BLOB hashes, JSON payload shape, run/reference
    consistency, checkpoint/proof references, autonomy version hashes, and
    optional world checkpoint file references. Issues are observations only.
    """
    path = Path(database).resolve()
    report = {"format": "taskmint.storage-integrity/1", "database": str(path),
              "status": "consistent", "checks": {}, "counts": {}, "issues": []}
    if not path.is_file():
        report["status"] = "issues_found"
        report["issues"].append({"code": "database_missing", "path": str(path)})
        return report

    def issue(code, **details):
        report["issues"].append({"code": code, **details})

    uri = path.as_uri() + "?mode=ro"
    try:
        db = sqlite3.connect(uri, uri=True, timeout=5)
        db.row_factory = sqlite3.Row
        try:
            integrity = db.execute("PRAGMA integrity_check").fetchone()[0]
            report["checks"]["sqlite_integrity"] = integrity
            if integrity != "ok":
                issue("sqlite_integrity_failure", result=integrity)
            tables = _tables(db)
            for table in ("artifacts", "runs", "events", "checkpoints", "proof_rows",
                          "research_runs", "autonomy_versions", "worlds10_jobs"):
                if table in tables:
                    report["counts"][table] = int(db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])

            run_ids = set()
            if "runs" in tables:
                for row in db.execute("SELECT id,state,report FROM runs"):
                    run_ids.add(row["id"])
                    if row["state"] not in RUN_STATES:
                        issue("invalid_run_state", run=row["id"], state=row["state"])
                    if row["state"] == "completed" and row["report"]:
                        result = _json(row["report"], None)
                        if result is None:
                            issue("malformed_run_report", run=row["id"])
            research_ids = set()
            if "research_runs" in tables:
                for row in db.execute("SELECT id,state,result FROM research_runs"):
                    research_ids.add(row["id"])
                    if row["state"] not in RUN_STATES:
                        issue("invalid_run_state", run=row["id"], state=row["state"])
                    if row["state"] == "completed" and row["result"]:
                        result = _json(row["result"], None)
                        if result is None:
                            issue("malformed_run_report", run=row["id"])

            if "artifacts" in tables:
                seen = set()
                for row in db.execute("SELECT id,sha,metadata,payload FROM artifacts"):
                    if row["id"] in seen:
                        issue("duplicate_artifact_id", artifact=row["id"])
                    seen.add(row["id"])
                    actual = hashlib.sha256(bytes(row["payload"])).hexdigest()
                    if actual != row["sha"]:
                        issue("artifact_hash_mismatch", artifact=row["id"], expected=row["sha"], actual=actual)
                    if _json(row["metadata"], None) is None:
                        issue("malformed_artifact_metadata", artifact=row["id"])

            if "checkpoints" in tables:
                for row in db.execute("SELECT run,method,model FROM checkpoints"):
                    if row["run"] not in run_ids:
                        issue("orphan_checkpoint", run=row["run"], method=row["method"])
                    parsed = _json(row["model"], None)
                    if parsed is None:
                        issue("malformed_checkpoint", run=row["run"], method=row["method"])

            if "proof_rows" in tables:
                for row in db.execute("SELECT run FROM proof_rows"):
                    if row["run"] not in run_ids:
                        issue("orphan_proof_reference", run=row["run"])

            if "autonomy_versions" in tables:
                seen_versions = set()
                versions = {}
                for row in db.execute("SELECT run,owner,role,payload,sha FROM autonomy_versions"):
                    key = (row["run"], row["role"])
                    if key in seen_versions:
                        issue("duplicate_candidate_version", run=row["run"], role=row["role"])
                    seen_versions.add(key)
                    actual = hashlib.sha256(bytes(row["payload"])).hexdigest()
                    if actual != row["sha"]:
                        issue("version_hash_mismatch", run=row["run"], role=row["role"], expected=row["sha"], actual=actual)
                    if row["run"] not in research_ids:
                        issue("orphan_candidate_version", run=row["run"], role=row["role"])
                    versions.setdefault(row["run"], {})[row["role"]] = bytes(row["payload"])

                if "research_runs" in tables:
                    for row in db.execute("SELECT id,state,result FROM research_runs"):
                        result = _json(row["result"], None)
                        lineage = result.get("lineage") if isinstance(result, dict) else None
                        if not isinstance(lineage, dict):
                            continue  # Historical jobs predate explicit lineage manifests.
                        current = versions.get(row["id"], {})
                        expected_version = lineage.get("selected_version")
                        accepted = bool((result.get("proof") or {}).get("accepted")) if isinstance(result.get("proof"), dict) else False
                        if expected_version not in ("candidate", "original") or (expected_version == "candidate") != accepted:
                            issue("proof_lineage_selection_mismatch", run=row["id"])
                        candidate_bytes = current.get("candidate")
                        if candidate_bytes is not None:
                            try:
                                candidate_obj = json.loads(candidate_bytes)
                                canonical = json.dumps(candidate_obj, sort_keys=True, allow_nan=False).encode()
                                actual = hashlib.sha256(canonical).hexdigest()
                                if actual != lineage.get("candidate_artifact_sha256"):
                                    issue("candidate_lineage_hash_mismatch", run=row["id"],
                                          expected=lineage.get("candidate_artifact_sha256"), actual=actual)
                            except (ValueError, TypeError, json.JSONDecodeError):
                                issue("candidate_version_malformed", run=row["id"])
                        elif row["state"] == "completed" and expected_version == "candidate":
                            issue("candidate_version_missing", run=row["id"])
                        if row["state"] == "completed" and not {"original", "candidate"}.issubset(current):
                            issue("completed_job_versions_incomplete", run=row["id"], roles=sorted(current))

            if "worlds10_jobs" in tables and world_root is not None:
                root = Path(world_root).resolve()
                for row in db.execute("SELECT id,state,progress FROM worlds10_jobs"):
                    progress = _json(row["progress"], None)
                    if progress is None:
                        issue("malformed_world_metadata", job=row["id"])
                        continue
                    file = root / row["id"] / "checkpoint.json"
                    if row["state"] in ("completed", "paused") and not file.is_file():
                        issue("world_checkpoint_missing", job=row["id"], state=row["state"])
                    if file.is_file():
                        try:
                            raw = file.read_bytes()
                            payload = json.loads(raw)
                            declared = payload.get("checkpoint_sha256")
                            if declared is not None:
                                unsigned = dict(payload)
                                unsigned.pop("checkpoint_sha256", None)
                                canonical = json.dumps(unsigned, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
                                actual = hashlib.sha256(canonical).hexdigest()
                                if actual != declared:
                                    issue("world_checkpoint_hash_mismatch", job=row["id"], expected=declared, actual=actual)
                        except (OSError, ValueError, TypeError, json.JSONDecodeError):
                            issue("world_checkpoint_corrupt", job=row["id"])
        finally:
            db.close()
    except sqlite3.DatabaseError as exc:
        report["checks"]["sqlite_integrity"] = "unavailable"
        issue("database_unreadable", error=str(exc))
    if report["issues"]:
        report["status"] = "issues_found"
    return report
