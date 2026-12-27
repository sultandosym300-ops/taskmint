import time
import os
import signal
import subprocess
import sys
import json
from pathlib import Path

import pytest

from fastapi.testclient import TestClient as RawClient

from backend.demo import synthetic
from backend.main import create_app
from backend.store import Store
from workers.supervisor import Supervisor


BASE = "/api/v1"


class TestClient(RawClient):
    __test__ = False

    def __enter__(self):
        super().__enter__()
        response = self.post(BASE + "/auth/register", json={
            "email": "researcher@example.test", "password": "research-test-passphrase",
            "confirm_password": "research-test-passphrase",
        })
        if response.status_code == 409:
            response = self.post(BASE + "/auth/login", json={
                "email": "researcher@example.test", "password": "research-test-passphrase",
            })
        assert response.status_code in (200, 201), response.text
        self.headers["X-CSRF-Token"] = response.json()["csrfToken"]
        return self


def wait(client, run):
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        row = client.get(f"{BASE}/runs/{run}").json()
        if row["state"] not in ("queued", "running"):
            return row
        time.sleep(.15)
    raise AssertionError("experiment timed out")


def register(client, task):
    model, csv = synthetic(task)
    first = client.post(f"{BASE}/imports/model?name=Imported+model", content=model)
    assert first.status_code == 201, first.text
    ident = first.json()["id"]
    second = client.post(f"{BASE}/imports/dataset?model_id={ident}&name=Imported+data", content=csv)
    assert second.status_code == 201, second.text
    return {"model": ident, "dataset": second.json()["id"], "metric": "mae" if task == "regression" else "log_loss"}


def test_worker_http_upload_proof_memory_and_protected_holdout(tmp_path):
    db = tmp_path / "proof.sqlite"
    with TestClient(create_app(db, False)) as client:
        config = register(client, "regression")
        renamed = client.patch(f"{BASE}/artifacts/{config['model']}", json={"name": "Renamed model"})
        assert renamed.status_code == 200 and renamed.json()["name"] == "Renamed model"
        assert client.patch(f"{BASE}/artifacts/{config['model']}", json={"name": " "}).status_code == 422
        assert client.post(BASE + "/runs", json={**config, "metric": "log_loss"}).status_code == 422
        launch = client.post(BASE + "/runs", json=config)
        assert launch.status_code == 202, launch.text
        ident = launch.json()["id"]
        report = wait(client, ident)
        assert report["state"] == "completed", report
        assert report["report"]["proof"]["accepted"]
        assert report["report"]["download_available"] and "candidate" not in report["report"]
        response = client.get(f"{BASE}/runs/{ident}/checkpoint")
        assert response.status_code == 200 and response.json()["version"] == "taskmint.mlp/1"
        assert response.headers["content-disposition"].startswith("attachment")
        assert len(client.get(BASE + "/memory").json()) == 3
        assert client.post(BASE + "/runs", json=config).status_code == 422
        # A second registration of the same content must not bypass holdout consumption.
        assert client.post(BASE + "/runs", json=register(client, "regression")).status_code == 422
        model, csv = synthetic("regression")
        del model
        relabeled = client.post(f"{BASE}/imports/dataset?model_id={config['model']}",
                                content=csv.replace(b"high range", b"alternate label"))
        assert relabeled.status_code == 201
        assert "_holdout_keys" not in relabeled.json()["metadata"]
        assert client.post(BASE + "/runs", json={**config, "dataset": relabeled.json()["id"]}).status_code == 422
        assert client.post(f"{BASE}/runs/{ident}/cancel").status_code == 409
    with TestClient(create_app(db, False)) as client:
        assert client.get(f"{BASE}/runs/{ident}").json()["state"] == "completed"


def test_rejections_and_cancel(tmp_path):
    with TestClient(create_app(tmp_path / "bad.sqlite", False)) as client:
        assert client.post(BASE + "/imports/model", content=b"pickle").status_code == 422
        assert client.post(BASE + "/imports/model", content=b"x" * 250_001).status_code == 413
        assert client.post(BASE + "/samples/regression", headers={"Origin": "https://example.org"}).status_code == 403
        assert client.get(BASE + "/health", headers={"Host": "example.org"}).status_code == 400
        assert client.post(BASE + "/worlds/shop", json={"actions": ["x"] * 12000}).status_code == 413
        pair = client.post(BASE + "/samples/regression").json()
        launch = client.post(BASE + "/runs", json={
            "model": pair["model"]["id"], "dataset": pair["dataset"]["id"], "metric": "mae",
            "epochs": 100, "trials": 4,
        })
        assert launch.status_code == 202
        ident = launch.json()["id"]
        assert client.post(f"{BASE}/runs/{ident}/cancel").json()["state"] == "cancelled"
        assert client.get(f"{BASE}/runs/{ident}/checkpoint").status_code == 404


def test_restarts_record_interruption(tmp_path):
    store = Store(tmp_path / "recover.sqlite")
    store.setup()
    model = store.artifact("model", "M", b"data", {})
    dataset = store.artifact("dataset", "D", b"data", {"synthetic": True, "fingerprint": "test"})
    run = store.create_run(model, dataset, {"seconds": 5})
    assert store.claim()["id"] == run["id"]
    supervisor = Supervisor(store)
    supervisor.start()
    try:
        assert store.run(run["id"])["state"] == "failed"
        with pytest.raises(RuntimeError, match="already owns"):
            Supervisor(store).start()
    finally:
        supervisor.close()


def test_killed_worker_process_recovers_as_failed_without_publishing_candidate(tmp_path):
    """Exercise a real worker death and a separate recovery process on one DB."""
    path = tmp_path / "worker-crash.sqlite"
    store = Store(path)
    store.setup()
    model_payload, dataset_payload = synthetic("regression")
    model = store.artifact("model", "baseline", model_payload, {})
    dataset = store.artifact("dataset", "crash fixture", dataset_payload,
                             {"synthetic": True, "fingerprint": "crash-fixture", "_holdout_keys": []})
    run = store.create_run(model, dataset, {
        "metric": "mae", "trials": 3, "epochs": 100, "seconds": 60,
        "tolerance": .07, "seed": 42,
    })
    assert store.claim()["id"] == run["id"]
    baseline_sha = store.get_artifact(model["id"], "model")["sha"]

    root = Path(__file__).resolve().parents[1]
    child = subprocess.Popen([sys.executable, "-m", "workers.job", str(path), run["id"]], cwd=root,
                             env={**os.environ, "PYTHONUNBUFFERED": "1"})
    try:
        deadline = time.monotonic() + 15
        checkpoint_seen = False
        while time.monotonic() < deadline and child.poll() is None:
            with store.conn() as db:
                checkpoint_seen = db.execute("SELECT 1 FROM checkpoints WHERE run=? LIMIT 1",
                                             (run["id"],)).fetchone() is not None
                payloads = db.execute("SELECT payload FROM events WHERE run=?", (run["id"],)).fetchall()
                epoch_seen = any(json.loads(row[0]).get("type") == "epoch" for row in payloads)
            if checkpoint_seen and epoch_seen:
                break
            time.sleep(.03)
        assert checkpoint_seen and epoch_seen, "Worker did not reach a durable checkpoint before timeout"
        if os.name == "nt":
            child.send_signal(signal.SIGTERM)
        else:
            child.send_signal(signal.SIGKILL)
        child.wait(timeout=5)
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=5)

    # Start a fresh TaskMint app in an independent OS process on the same DB.
    recovery = subprocess.run([
        sys.executable, "-c",
        "from fastapi.testclient import TestClient; from backend.main import create_app; "
        "from backend.store import Store; import sys; p=sys.argv[1]; i=sys.argv[2]; "
        "c=TestClient(create_app(p,False)); c.__enter__(); r=Store(p).run(i); "
        "print(r['state'], bool(r['report']), r['error']); c.__exit__(None,None,None)",
        str(path), run["id"],
    ], cwd=root, capture_output=True, text=True, timeout=15)
    assert recovery.returncode == 0, recovery.stderr
    assert recovery.stdout.startswith("failed False Local service restarted during the experiment")
    assert store.get_artifact(model["id"], "model")["sha"] == baseline_sha
    assert store.run(run["id"])["report"] is None
    with store.conn() as db:
        assert db.execute("SELECT COUNT(*) FROM checkpoints WHERE run=?", (run["id"],)).fetchone()[0] > 0
        assert db.execute("SELECT COUNT(*) FROM autonomy_versions WHERE run=?", (run["id"],)).fetchone()[0] == 0
