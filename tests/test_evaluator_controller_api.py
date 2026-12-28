import time
import json

import numpy as np
from fastapi.testclient import TestClient

from evaluator import service
from evaluator.client import EvaluatorClient
from workers.supervisor import benchmark_worker_environment


def setup_controller_api(monkeypatch, tmp_path):
    root = tmp_path / "protected"
    monkeypatch.setattr(service, "ROOT", root)
    monkeypatch.setattr(service, "DB", root / "evaluator.sqlite3")
    monkeypatch.setattr(service, "DATA", root / "holdouts")
    monkeypatch.setenv("TASKMINT_EVALUATOR_CONTROLLER_TOKEN", "controller-secret-" + "x" * 40)
    service.initialize()
    meta = {"dataset_id": "fixture-v1", "dataset_sha256": "d" * 64,
            "task": "regression", "classes": 0, "target_mean": 0., "target_scale": 1.}
    x = np.asarray([[0.], [1.], [2.]], dtype=np.float64)
    y = np.asarray([0., 1., 2.], dtype=np.float64)
    split_sha = service.digest(x.astype("<f8").tobytes() + y.astype("<f8").tobytes() + service.canonical(meta).encode())
    np.savez_compressed(service.DATA / f"fixture-v1-{split_sha}.npz", x=x, y=y,
                        meta=np.asarray(service.canonical(meta)))
    return TestClient(service.app), split_sha


def test_trusted_controller_can_issue_scoped_single_use_grant(monkeypatch, tmp_path):
    client, split_sha = setup_controller_api(monkeypatch, tmp_path)
    headers = {"Authorization": "Bearer controller-secret-" + "x" * 40}
    request = {"session_id": "s1", "owner_id": "o1", "experiment_id": "e1", "attempt_id": "a1",
               "protocol_sha256": "a" * 64, "dataset_id": "fixture-v1", "dataset_sha256": "d" * 64,
               "split_sha256": split_sha, "artifact_sha256": "b" * 64,
               "purpose": "confirmatory", "ttl_seconds": 300}

    denied = client.post("/v1/admin/grants", json=request,
                         headers={"Authorization": "Bearer wrong-controller-secret"})
    assert denied.status_code == 401

    response = client.post("/v1/admin/grants", json=request, headers=headers)
    assert response.status_code == 201
    grant = response.json()
    assert len(grant["authorization_token"]) >= 32
    assert grant["expires_at"] >= int(time.time())
    with service.connect() as db:
        row = db.execute("SELECT * FROM grants WHERE session_id='s1'").fetchone()
    assert row["experiment_id"] == "e1" and row["attempt_id"] == "a1"
    assert row["dataset_id"] == "fixture-v1" and row["split_sha256"] == split_sha
    assert row["artifact_sha256"] == "b" * 64 and row["cancelled"] == 0

    replay = client.post("/v1/admin/grants", json=request, headers=headers)
    assert replay.status_code == 409


def test_controller_grant_api_fails_closed_when_secret_is_missing(monkeypatch, tmp_path):
    client, split_sha = setup_controller_api(monkeypatch, tmp_path)
    monkeypatch.delenv("TASKMINT_EVALUATOR_CONTROLLER_TOKEN")
    request = {"session_id": "s1", "owner_id": "o1", "experiment_id": "e1", "attempt_id": "a1",
               "protocol_sha256": "a" * 64, "dataset_id": "fixture-v1", "dataset_sha256": "d" * 64,
               "split_sha256": split_sha, "artifact_sha256": "b" * 64,
               "purpose": "confirmatory", "ttl_seconds": 300}
    response = client.post("/v1/admin/grants", json=request,
                           headers={"Authorization": "Bearer " + "x" * 60})
    assert response.status_code == 503
    with service.connect() as db:
        assert db.execute("SELECT COUNT(*) FROM grants").fetchone()[0] == 0


def test_authenticated_controller_can_stage_protected_holdout(monkeypatch, tmp_path):
    root = tmp_path / "protected"
    monkeypatch.setattr(service, "ROOT", root)
    monkeypatch.setattr(service, "DB", root / "evaluator.sqlite3")
    monkeypatch.setattr(service, "DATA", root / "holdouts")
    controller_token = "controller-secret-" + "x" * 40
    monkeypatch.setenv("TASKMINT_EVALUATOR_CONTROLLER_TOKEN", controller_token)
    service.initialize()
    client = TestClient(service.app)
    body = {"dataset_id": "fixture-stage", "dataset_sha256": "d" * 64,
            "task": "regression", "classes": 0, "target_mean": 0., "target_scale": 1.,
            "x": [[0.], [1.], [2.]], "y": [0., 1., 2.]}
    denied = client.post("/v1/admin/holdouts", json=body,
                         headers={"Authorization": "Bearer wrong-controller-secret"})
    assert denied.status_code == 401
    response = client.post("/v1/admin/holdouts", json=body,
                           headers={"Authorization": "Bearer " + controller_token})
    assert response.status_code == 201
    identity = response.json()
    path = service.DATA / f"{identity['dataset_id']}-{identity['split_sha256']}.npz"
    with np.load(path, allow_pickle=False) as archive:
        assert np.array_equal(archive["x"], np.asarray(body["x"]))
        assert np.array_equal(archive["y"], np.asarray(body["y"]))
        assert json.loads(str(archive["meta"].item()))["dataset_sha256"] == "d" * 64
    duplicate = client.post("/v1/admin/holdouts", json=body,
                            headers={"Authorization": "Bearer " + controller_token})
    assert duplicate.status_code == 200
    assert duplicate.json()["split_sha256"] == identity["split_sha256"]


def test_repeated_sealed_evaluation_returns_saved_result_without_reopening_holdout(monkeypatch, tmp_path):
    client, split_sha = setup_controller_api(monkeypatch, tmp_path)
    headers = {"Authorization": "Bearer controller-secret-" + "x" * 40}
    grant_request = {"session_id": "retry-session", "owner_id": "owner",
                     "experiment_id": "experiment", "attempt_id": "attempt",
                     "protocol_sha256": "a" * 64, "dataset_id": "fixture-v1",
                     "dataset_sha256": "d" * 64, "split_sha256": split_sha,
                     "artifact_sha256": "", "purpose": "confirmatory", "ttl_seconds": 300}
    artifact = {"format": "taskmint.benchmark-mlp/1", "hidden_activation": "relu",
                "weights": [[[1.0]], [[1.0]]], "biases": [[0.0], [0.0]],
                "classes": None, "temperature": 1.0}
    grant_request["artifact_sha256"] = service.digest(artifact)
    grant = client.post("/v1/admin/grants", json=grant_request, headers=headers).json()
    request = {key: grant_request[key] for key in
               ("session_id", "owner_id", "experiment_id", "attempt_id", "protocol_sha256",
                "dataset_id", "dataset_sha256", "split_sha256", "artifact_sha256", "purpose")}
    request.update({"artifact": artifact, "expires_at": grant["expires_at"],
                    "authorization_token": grant["authorization_token"]})
    calls = []
    holdout_reads = []
    predict = service._predict
    load = service.np.load

    def counted_predict(*args):
        calls.append(1)
        return predict(*args)

    def counted_load(*args, **kwargs):
        holdout_reads.append(1)
        return load(*args, **kwargs)

    monkeypatch.setattr(service, "_predict", counted_predict)
    monkeypatch.setattr(service.np, "load", counted_load)
    auth = {"Authorization": "Bearer " + grant["authorization_token"]}
    first = client.post("/v1/evaluate", json=request, headers=auth)
    replay = client.post("/v1/evaluate", json=request, headers=auth)
    assert first.status_code == replay.status_code == 200
    assert first.json()["result"] == replay.json()["result"]
    assert first.json()["result_sha256"] == replay.json()["result_sha256"]
    assert first.json()["replayed"] is False
    assert replay.json()["replayed"] is True
    assert calls == [1]
    assert holdout_reads == [1]


def test_controller_client_sends_scoped_grant_without_retaining_credential(monkeypatch):
    observed = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read(self):
            return b'{"authorization_token":"one-use"}'

    def fake_urlopen(request, timeout):
        observed["url"] = request.full_url
        observed["authorization"] = request.get_header("Authorization")
        observed["body"] = json.loads(request.data)
        observed["timeout"] = timeout
        return Response()

    monkeypatch.setattr("evaluator.client.urlopen", fake_urlopen)
    client = EvaluatorClient(timeout=2)
    result = client.create_grant({"attempt_id": "a1"}, "private-controller-token" + "x" * 20)
    assert result["authorization_token"] == "one-use"
    assert observed["url"] == "http://127.0.0.1:8781/v1/admin/grants"
    assert observed["authorization"].startswith("Bearer private-controller-token")
    assert observed["body"] == {"attempt_id": "a1"}
    assert not hasattr(client, "controller_token")


def test_controller_client_stages_holdout_only_to_evaluator(monkeypatch):
    observed = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read(self):
            return b'{"split_sha256":"' + b"a" * 64 + b'"}'

    def fake_urlopen(request, timeout):
        observed["url"] = request.full_url
        observed["authorization"] = request.get_header("Authorization")
        observed["body"] = json.loads(request.data)
        return Response()

    monkeypatch.setattr("evaluator.client.urlopen", fake_urlopen)
    client = EvaluatorClient()
    token = "controller-token-" + "x" * 40
    payload = {"dataset_id": "holdout-v1", "x": [[1.]], "y": [2.]}
    result = client.provision_holdout(payload, token)
    assert result["split_sha256"] == "a" * 64
    assert observed["url"].endswith("/v1/admin/holdouts")
    assert observed["authorization"] == "Bearer " + token
    assert observed["body"] == payload


def test_worker_environment_does_not_receive_evaluator_credentials():
    from workers.supervisor import benchmark_worker_environment

    source = {"PATH": "safe", "TASKMINT_EVALUATOR_CONTROLLER_TOKEN": "secret",
              "TASKMINT_EVALUATOR_ADMIN_KEY": "also-secret", "TASKMINT_EVALUATOR_ROOT": "/var/lib/evaluator"}
    worker = benchmark_worker_environment(source)
    assert worker == {"PATH": "safe", "TASKMINT_EVALUATOR_ROOT": "/var/lib/evaluator"}
    assert source["TASKMINT_EVALUATOR_CONTROLLER_TOKEN"] == "secret"
