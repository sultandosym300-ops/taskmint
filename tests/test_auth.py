import json
import sqlite3
from pathlib import Path
from time import time

from fastapi.testclient import TestClient
import pytest

from backend.main import create_app
from backend.store import Store

PASSWORD = "a-strong-local-passphrase-2026"


def register(client, email):
    response = client.post("/api/v1/auth/register", json={
        "email": email, "password": PASSWORD, "confirm_password": PASSWORD,
    })
    assert response.status_code == 201, response.text
    client.headers["X-CSRF-Token"] = response.json()["csrfToken"]
    return response


def test_server_protection_sessions_logout_and_expiry(tmp_path):
    path = tmp_path / "accounts.sqlite3"
    app = create_app(path, False)
    with TestClient(app) as client:
        assert client.get("/api/v1/artifacts").status_code == 401
        assert client.get("/studio/", follow_redirects=False).status_code == 303
        registered = register(client, "first@example.test")
        assert "HttpOnly" in registered.headers["set-cookie"]
        assert "SameSite=lax" in registered.headers["set-cookie"]
        assert client.get("/api/v1/auth/session").json()["user"]["email"] == "first@example.test"
        cookie = client.cookies.get("taskmint_session")
        assert client.get("/api/v1/artifacts").status_code == 200
        assert client.post("/api/v1/auth/logout").status_code == 200
        assert client.get("/api/v1/artifacts").status_code == 401
        client.cookies.set("taskmint_session", cookie, domain="testserver.local", path="/")
        assert client.get("/api/v1/artifacts").status_code == 401
        login = client.post("/api/v1/auth/login", json={"email": "first@example.test", "password": PASSWORD})
        assert login.status_code == 200
        assert client.cookies.get("taskmint_session") != cookie
        with sqlite3.connect(path) as db:
            db.execute("UPDATE sessions SET expires=?", (time() - 1,))
        assert client.get("/api/v1/artifacts").status_code == 401


def test_tenant_isolation_and_csrf(tmp_path):
    app = create_app(tmp_path / "tenants.sqlite3", False)
    with TestClient(app) as client:
        register(client, "one@example.test")
        pair = client.post("/api/v1/samples/regression").json()
        config = {"model": pair["model"]["id"], "dataset": pair["dataset"]["id"], "metric": "mae"}
        run = client.post("/api/v1/runs", json=config).json()
        client.post("/api/v1/auth/logout")
        register(client, "two@example.test")
        assert client.get("/api/v1/artifacts").json() == []
        assert client.get("/api/v1/runs").json() == []
        assert client.get("/api/v1/memory").json() == []
        assert client.get("/api/v1/runs/" + run["id"]).status_code == 404
        assert client.get("/api/v1/runs/" + run["id"] + "/checkpoint").status_code == 404
        assert client.get("/api/v1/runs/" + run["id"] + "/report").status_code == 404
        assert client.post("/api/v1/runs/" + run["id"] + "/cancel").status_code == 404
        assert client.post("/api/v1/runs", json=config).status_code == 404
        assert client.patch("/api/v1/artifacts/" + pair["model"]["id"],
                            json={"name": "Stolen"}).status_code == 404
        client.headers.pop("X-CSRF-Token")
        assert client.post("/api/v1/samples/regression").status_code == 403
        assert client.post("/api/v1/auth/logout").status_code == 403
        assert client.post("/api/v1/auth/login", json={
            "email": "two@example.test", "password": PASSWORD,
        }, headers={"Origin": "https://attacker.example"}).status_code == 403

def test_registration_validation_password_change_and_limits(tmp_path):
    path = tmp_path / "validation.sqlite3"
    with TestClient(create_app(path, False)) as client:
        assert client.post("/api/v1/auth/register", json={
            "email": "bad", "password": PASSWORD, "confirm_password": PASSWORD,
        }).status_code == 422
        register(client, "person@example.test")
        assert client.post("/api/v1/auth/register", json={
            "email": "person@example.test", "password": PASSWORD, "confirm_password": PASSWORD,
        }).status_code == 409
        changed = client.post("/api/v1/auth/password", json={
            "current_password": PASSWORD, "password": PASSWORD + "-changed",
            "confirm_password": PASSWORD + "-changed",
        })
        assert changed.status_code == 200
        assert changed.json()["csrfToken"] != client.headers["X-CSRF-Token"]
        client.headers["X-CSRF-Token"] = changed.json()["csrfToken"]
        client.post("/api/v1/auth/logout")
        for _ in range(12):
            response = client.post("/api/v1/auth/login", json={"email": "person@example.test", "password": PASSWORD})
            assert response.status_code == 401
        assert client.post("/api/v1/auth/login", json={
            "email": "person@example.test", "password": PASSWORD,
        }).status_code == 429
        with sqlite3.connect(path) as db:
            hashed = db.execute("SELECT password FROM users").fetchone()[0]
            assert hashed.startswith("$argon2id$") and PASSWORD not in hashed


def test_first_account_cannot_claim_the_local_workspace(tmp_path):
    path = tmp_path / "legacy.sqlite3"
    store = Store(path)
    store.setup()
    artifact = store.artifact("model", "Existing local model", b"weights", {"task": "regression"})
    with TestClient(create_app(path, False)) as client:
        register(client, "owner@example.test")
        assert client.get("/api/v1/artifacts").json() == []
        client.post("/api/v1/auth/logout")
        register(client, "new@example.test")
        assert client.get("/api/v1/artifacts").json() == []
    with store.conn() as db:
        saved = db.execute("SELECT owner,payload FROM artifacts WHERE id=?", (artifact["id"],)).fetchone()
        assert saved["owner"] is None and saved["payload"] == b"weights"


def test_legacy_assignment_requires_named_owner_and_is_not_reassignable(tmp_path):
    from backend.ownership import assign_legacy

    path = tmp_path / "legacy-owner.sqlite3"
    store = Store(path)
    store.setup()
    model = store.artifact("model", "Legacy", b"weights", {})
    dataset = store.artifact("dataset", "Legacy data", b"values", {})
    legacy_run = "b" * 32
    with store.conn() as db:
        db.execute("""INSERT INTO runs(id,model,dataset,fingerprint,state,config,report,created,updated)
            VALUES (?,?,?,?,?,?,?,?,?)""", (legacy_run, model["id"], dataset["id"], "legacy-fingerprint",
            "completed", "{}", '{"proof":{"accepted":true}}', "then", "then"))
        db.execute("INSERT INTO holdouts VALUES (?,?,?)", ("legacy-fingerprint", legacy_run, ""))
        db.execute("INSERT INTO proof_rows VALUES (?,?,?)", ("legacy-row", legacy_run, ""))
        db.execute("INSERT INTO memory VALUES (?,?,?,?)", (legacy_run, "method", "legacy-fingerprint", '{"value":1}'))
        db.execute("INSERT INTO checkpoints VALUES (?,?,?)", (legacy_run, "method", '{"weights":1}'))
    with TestClient(create_app(path, False)) as client:
        register(client, "random-first@example.test")
        register(client, "designated-owner@example.test")
    preview = assign_legacy(path, "designated-owner@example.test")
    assert preview["applied"] is False and preview["artifacts"] == 2 and preview["runs"] == 1
    with store.conn() as db:
        assert db.execute("SELECT owner FROM artifacts").fetchone()[0] is None
    result = assign_legacy(path, "designated-owner@example.test", apply=True)
    assert result["applied"] is True and result["artifacts"] == 2
    assert Path(result["backup"]).is_file()
    with sqlite3.connect(result["backup"]) as backup:
        assert backup.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert backup.execute("SELECT owner FROM runs").fetchone()[0] is None
    with store.conn() as db:
        assert db.execute("SELECT owner FROM runs WHERE id=?", (legacy_run,)).fetchone()[0] == result["owner"]
        assert db.execute("SELECT owner FROM holdouts").fetchone()[0] == result["owner"]
        assert db.execute("SELECT owner FROM proof_rows").fetchone()[0] == result["owner"]
        assert db.execute("SELECT model FROM checkpoints").fetchone()[0] == '{"weights":1}'
        assert db.execute("SELECT entry FROM memory").fetchone()[0] == '{"value":1}'
    assert assign_legacy(path, "designated-owner@example.test", apply=True)["already_assigned"] is True
    with pytest.raises(ValueError, match="already assigned"):
        assign_legacy(path, "random-first@example.test", apply=True)
    with pytest.raises(ValueError, match="registered"):
        assign_legacy(path, "unknown@example.test", apply=True)
    with TestClient(create_app(path, False)) as client:
        response = client.post("/api/v1/auth/login", json={"email": "designated-owner@example.test", "password": PASSWORD})
        client.headers["X-CSRF-Token"] = response.json()["csrfToken"]
        assert {r["id"] for r in client.get("/api/v1/artifacts").json()} == {model["id"], dataset["id"]}
        assert client.get(f"/api/v1/runs/{legacy_run}/report").json()["proof"]["accepted"] is True
        client.post("/api/v1/auth/logout")
        response = client.post("/api/v1/auth/login", json={"email": "random-first@example.test", "password": PASSWORD})
        assert client.get("/api/v1/artifacts").json() == []
        assert client.get(f"/api/v1/runs/{legacy_run}/report").status_code == 404


def test_assignment_refuses_live_server_and_mistyped_database(tmp_path):
    from backend.ownership import assign_legacy

    path = tmp_path / "running.sqlite3"
    with TestClient(create_app(path, False)) as client:
        register(client, "owner@example.test")
        with pytest.raises(RuntimeError, match="supervisor"):
            assign_legacy(path, "owner@example.test", apply=True)
    absent = tmp_path / "typo.sqlite3"
    with pytest.raises(ValueError, match="does not exist"):
        assign_legacy(absent, "owner@example.test", apply=True)
    assert not absent.exists()


def test_completed_files_and_upload_identifiers_are_owner_scoped(tmp_path):
    path = tmp_path / "downloads.sqlite3"
    store = Store(path)
    with TestClient(create_app(path, False)) as client:
        registered = register(client, "owner@example.test")
        owner = registered.json()["user"]["id"]
        pair = client.post("/api/v1/samples/regression").json()
        model_id, dataset_id = pair["model"]["id"], pair["dataset"]["id"]
        raw = store.scoped(owner).get_artifact(model_id, "model")["payload"]
        run_id = "a" * 32
        with store.conn() as db:
            db.execute("""INSERT INTO runs(id,model,dataset,fingerprint,state,config,report,created,updated,owner)
                VALUES (?,?,?,?,?,?,?,?,?,?)""", (run_id, model_id, dataset_id, "test-fixture", "completed", "{}",
                json.dumps({"candidate": json.loads(raw), "proof": {"accepted": True}}), "now", "now", owner))
        assert client.get(f"/api/v1/runs/{run_id}/checkpoint").status_code == 200
        assert client.get(f"/api/v1/runs/{run_id}/report").status_code == 200
        assert client.post("/api/v1/auth/logout").status_code == 200
        login = client.post("/api/v1/auth/login", json={"email": "owner@example.test", "password": PASSWORD})
        client.headers["X-CSRF-Token"] = login.json()["csrfToken"]
        assert client.get(f"/api/v1/runs/{run_id}/checkpoint").status_code == 200
        register(client, "other@example.test")
        assert client.get(f"/api/v1/runs/{run_id}/checkpoint").status_code == 404
        assert client.get(f"/api/v1/runs/{run_id}/report").status_code == 404
        assert client.post(f"/api/v1/imports/dataset?model_id={model_id}", content="length,width,density,target\n1,2,3,4").status_code == 404
        assert client.get("/api/v1/runs/../../data/taskmint.sqlite3/report").status_code in (404, 422)
        assert client.get("/data/taskmint.sqlite3").status_code == 404
        assert client.post("/api/v1/imports/model", content=b"cos\nsystem\n(S'echo unsafe'\ntR.").status_code == 422


def test_password_revocation_cannot_race_with_a_login(tmp_path, monkeypatch):
    from backend import auth

    path = tmp_path / "race.sqlite3"
    with TestClient(create_app(path, False)) as client:
        register(client, "race@example.test")
        client.post("/api/v1/auth/logout")
        real = auth.passwords

        class ConcurrentPasswordChange:
            def verify(self, hashed, password):
                real.verify(hashed, password)
                # Another authenticated browser changes the password after verification.
                with sqlite3.connect(path) as db:
                    db.execute("UPDATE users SET password=?", (real.hash(PASSWORD + "-changed"),))
                    db.execute("DELETE FROM sessions")
                return True

            def check_needs_rehash(self, hashed):
                return real.check_needs_rehash(hashed)

        monkeypatch.setattr(auth, "passwords", ConcurrentPasswordChange())
        response = client.post("/api/v1/auth/login", json={"email": "race@example.test", "password": PASSWORD})
        assert response.status_code == 401
        with sqlite3.connect(path) as db:
            assert db.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == 0
