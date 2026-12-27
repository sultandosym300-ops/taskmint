import hashlib
import json
import sqlite3

from backend.store import Store
from backend.storage_integrity import audit_storage


def test_audit_reports_intact_database_without_mutating_it(tmp_path):
    db_path = tmp_path / "taskmint.sqlite3"
    store = Store(db_path)
    store.setup()
    model = store.artifact("model", "baseline", b"model-v1", {})
    store.artifact("dataset", "data", b"dataset-v1", {"synthetic": True, "fingerprint": "fixture"})
    before = db_path.read_bytes()

    report = audit_storage(db_path)

    assert report["status"] == "consistent"
    assert report["checks"]["sqlite_integrity"] == "ok"
    assert report["counts"]["artifacts"] == 2
    assert report["issues"] == []
    assert db_path.read_bytes() == before
    assert store.get_artifact(model["id"], "model")["sha"] == hashlib.sha256(b"model-v1").hexdigest()


def test_audit_detects_artifact_hash_mismatch_without_repair(tmp_path):
    db_path = tmp_path / "taskmint.sqlite3"
    store = Store(db_path)
    store.setup()
    model = store.artifact("model", "baseline", b"model-v1", {})
    with store.conn() as db:
        db.execute("UPDATE artifacts SET payload=? WHERE id=?", (b"changed", model["id"]))
    before = store.get_artifact(model["id"], "model")["payload"]

    report = audit_storage(db_path)

    assert report["status"] == "issues_found"
    assert any(issue["code"] == "artifact_hash_mismatch" for issue in report["issues"])
    assert store.get_artifact(model["id"], "model")["payload"] == before


def test_audit_detects_orphan_checkpoint_and_invalid_run_state(tmp_path):
    db_path = tmp_path / "taskmint.sqlite3"
    store = Store(db_path)
    store.setup()
    db = sqlite3.connect(db_path)
    db.execute("PRAGMA foreign_keys=OFF")
    with db:
        db.execute("INSERT INTO users VALUES(?,?,?,?)", ("owner", "owner@example.test", "hash", "now"))
        db.execute("INSERT INTO checkpoints(run,method,model) VALUES(?,?,?)", ("orphan-run", "m", "{}"))
        db.execute("INSERT INTO research_runs VALUES(?,?,?,?,?,?,?,?,?)",
                   ("bad-state", "owner", "mystery", "{}", "[]", None, None, "now", "now"))
    db.close()

    report = audit_storage(db_path)

    assert {issue["code"] for issue in report["issues"]} >= {"orphan_checkpoint", "invalid_run_state"}


def test_audit_detects_candidate_lineage_mismatch(tmp_path):
    db_path = tmp_path / "taskmint.sqlite3"
    store = Store(db_path)
    store.setup()
    original = b'{"model":"baseline"}'
    candidate = json.dumps({"model": "candidate"}, sort_keys=True).encode()
    result = {"proof": {"accepted": True}, "lineage": {
        "selected_version": "candidate", "candidate_artifact_sha256": "0" * 64}}
    db = sqlite3.connect(db_path)
    with db:
        db.execute("INSERT INTO users VALUES(?,?,?,?)", ("owner", "owner@example.test", "hash", "now"))
        db.execute("INSERT INTO research_runs VALUES(?,?,?,?,?,?,?,?,?)",
                   ("run", "owner", "completed", "{}", "[]", json.dumps(result), None, "now", "now"))
        for role, payload in (("original", original), ("candidate", candidate)):
            db.execute("INSERT INTO autonomy_versions VALUES(?,?,?,?,?,?,?)",
                       ("run", "owner", role, "json", role + ".json", payload, hashlib.sha256(payload).hexdigest()))
    db.close()

    report = audit_storage(db_path)

    assert any(issue["code"] == "candidate_lineage_hash_mismatch" for issue in report["issues"])
