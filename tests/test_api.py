import time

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
