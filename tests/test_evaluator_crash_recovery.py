import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pytest

from evaluator import service

try:
    import pwd
except ImportError:  # Windows has no POSIX account database.
    pwd = None


def _free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _wait_healthy(base, process):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if process.poll() is not None:
            error = process.communicate()[1]
            raise AssertionError(f"Evaluator exited during startup with {process.returncode}: {error}")
        try:
            with urlopen(base + "/health", timeout=.2) as response:
                if response.status == 200:
                    return
        except OSError:
            time.sleep(.05)
    process.terminate()
    error = process.communicate(timeout=5)[1]
    raise AssertionError(f"Evaluator did not become healthy: {error}")


def _start_evaluator(root, port, extra_pythonpath=None, pause_flag=None):
    env = dict(os.environ)
    env["TASKMINT_EVALUATOR_ROOT"] = str(root)
    repo = str(Path(__file__).resolve().parents[1])
    paths = [str(extra_pythonpath)] if extra_pythonpath else []
    paths.append(repo)
    env["PYTHONPATH"] = os.pathsep.join(paths)
    if pause_flag:
        env["TASKMINT_TEST_PAUSE_FLAG"] = str(pause_flag)
    else:
        env.pop("TASKMINT_TEST_PAUSE_FLAG", None)
    command = [sys.executable, "-m", "uvicorn", "evaluator.service:app", "--host", "127.0.0.1", "--port", str(port)]
    if os.name == "posix" and os.environ.get("TASKMINT_LINUX_IDENTITY_TESTS") == "1":
        run_env = ["TASKMINT_EVALUATOR_ROOT=" + str(root), "PYTHONPATH=" + env["PYTHONPATH"]]
        if pause_flag:
            run_env.append("TASKMINT_TEST_PAUSE_FLAG=" + str(pause_flag))
        command = ["runuser", "-u", "taskmint-evaluator", "--", "env", *run_env, *command]
    else:
        command = ["env", *[f"{key}={value}" for key, value in env.items() if key in
                    {"TASKMINT_EVALUATOR_ROOT", "PYTHONPATH", "TASKMINT_TEST_PAUSE_FLAG"}], *command]
    process = subprocess.Popen(command, cwd=repo, stdout=subprocess.DEVNULL,
                               stderr=subprocess.PIPE, text=True)
    _wait_healthy(f"http://127.0.0.1:{port}", process)
    return process


def _post_evaluation(base, request):
    payload = json.dumps(request, sort_keys=True, separators=(",", ":")).encode()
    headers = {"Content-Type": "application/json",
               "Authorization": "Bearer " + request["authorization_token"]}
    with urlopen(Request(base + "/v1/evaluate", payload, headers), timeout=20) as response:
        return response.status, json.loads(response.read())


def test_evaluator_process_crash_rolls_back_inflight_evaluation_and_retry_seals_once(monkeypatch, request):
    if (os.name != "posix" or os.geteuid() != 0 or
            os.environ.get("TASKMINT_LINUX_IDENTITY_TESTS") != "1"):
        pytest.skip("requires Linux root and the dedicated taskmint-evaluator UID")
    try:
        if pwd is None:
            raise KeyError("POSIX account database unavailable")
        evaluator_identity = pwd.getpwnam("taskmint-evaluator")
    except KeyError:
        pytest.skip("dedicated taskmint-evaluator UID is unavailable")
    root = Path(tempfile.mkdtemp(prefix="taskmint-evaluator-recovery-"))
    request.addfinalizer(lambda: shutil.rmtree(root, ignore_errors=True))
    monkeypatch.setattr(service, "ROOT", root)
    monkeypatch.setattr(service, "DB", root / "evaluator.sqlite3")
    monkeypatch.setattr(service, "DATA", root / "holdouts")
    controller_token = "controller-secret-" + "x" * 40
    monkeypatch.setenv("TASKMINT_EVALUATOR_CONTROLLER_TOKEN", controller_token)
    service.initialize()

    meta = {"dataset_id": "crash-fixture", "dataset_sha256": "d" * 64,
            "task": "regression", "classes": 0, "target_mean": 0., "target_scale": 1.}
    x = np.asarray([[0.], [1.], [2.]], dtype=np.float64)
    y = np.asarray([0., 1., 2.], dtype=np.float64)
    split_sha = service.digest(x.astype("<f8").tobytes() + y.astype("<f8").tobytes() + service.canonical(meta).encode())
    np.savez_compressed(service.DATA / f"crash-fixture-{split_sha}.npz", x=x, y=y,
                        meta=np.asarray(service.canonical(meta)))
    artifact = {"format": "taskmint.benchmark-mlp/1", "hidden_activation": "relu",
                "weights": [[[1.]], [[1.]]], "biases": [[0.], [0.]],
                "classes": None, "temperature": 1.}
    grant_request = {"session_id": "crash-session", "owner_id": "owner",
                     "experiment_id": "experiment", "attempt_id": "attempt",
                     "protocol_sha256": "a" * 64, "dataset_id": "crash-fixture",
                     "dataset_sha256": "d" * 64, "split_sha256": split_sha,
                     "artifact_sha256": service.digest(artifact), "purpose": "confirmatory",
                     "ttl_seconds": 300}
    from fastapi.testclient import TestClient
    grant_response = TestClient(service.app).post(
        "/v1/admin/grants", json=grant_request,
        headers={"Authorization": "Bearer " + controller_token})
    assert grant_response.status_code == 201
    grant = grant_response.json()
    request = {key: grant_request[key] for key in
               ("session_id", "owner_id", "experiment_id", "attempt_id", "protocol_sha256",
                "dataset_id", "dataset_sha256", "split_sha256", "artifact_sha256", "purpose")}
    request.update({"artifact": artifact, "expires_at": grant["expires_at"],
                    "authorization_token": grant["authorization_token"]})
    os.chown(root, evaluator_identity.pw_uid, evaluator_identity.pw_gid)
    os.chown(service.DATA, evaluator_identity.pw_uid, evaluator_identity.pw_gid)
    os.chown(service.DB, evaluator_identity.pw_uid, evaluator_identity.pw_gid)

    pause_flag = root / "entered-predict"
    hook_dir = root / "startup-hook"
    hook_dir.mkdir()
    os.chmod(hook_dir, 0o755)
    (hook_dir / "sitecustomize.py").write_text(
        "import os, time\n"
        "from pathlib import Path\n"
        "import evaluator.service as service\n"
        "original = service._predict\n"
        "flag = os.environ.get('TASKMINT_TEST_PAUSE_FLAG')\n"
        "if flag:\n"
        "    def pause_once(*args):\n"
        "        marker = Path(flag)\n"
        "        if not marker.exists():\n"
        "            marker.write_text('inside evaluation transaction')\n"
        "            time.sleep(120)\n"
        "        return original(*args)\n"
        "    service._predict = pause_once\n",
        encoding="utf-8")
    os.chmod(hook_dir / "sitecustomize.py", 0o644)

    port = _free_port()
    base = f"http://127.0.0.1:{port}"
    crashed = _start_evaluator(root, port, hook_dir, pause_flag)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(_post_evaluation, base, request)
        deadline = time.monotonic() + 10
        while not pause_flag.exists() and time.monotonic() < deadline:
            if crashed.poll() is not None:
                raise AssertionError("Evaluator exited before the injected crash point")
            time.sleep(.05)
        assert pause_flag.exists(), "Evaluator never entered the in-flight prediction"
        crashed.kill()
        crashed.wait(timeout=5)
        with pytest.raises(Exception):
            pending.result(timeout=10)

    with service.connect() as db:
        assert db.execute("SELECT COUNT(*) FROM evaluations").fetchone()[0] == 0

    restarted = _start_evaluator(root, port)
    try:
        status, sealed = _post_evaluation(base, request)
        assert status == 200 and sealed["status"] == "SEALED"
        assert sealed["replayed"] is False
        status, replay = _post_evaluation(base, request)
        assert status == 200 and replay["replayed"] is True
        assert replay["result"] == sealed["result"]
        assert replay["result_sha256"] == sealed["result_sha256"]
        with service.connect() as db:
            row = db.execute("SELECT state,request_sha256,result_sha256 FROM evaluations").fetchone()
            assert row["state"] == "SEALED"
            assert row["request_sha256"] == service.digest({k: v for k, v in request.items() if k != "authorization_token"})
            assert row["result_sha256"] == sealed["result_sha256"]
            assert db.execute("SELECT COUNT(*) FROM audit WHERE event='EVALUATION_SEALED'").fetchone()[0] == 1
    finally:
        restarted.terminate()
        restarted.wait(timeout=5)
