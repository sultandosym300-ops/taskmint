"""Real UID and protected-file checks; enabled only by Linux CI/deployment gate."""
import json
import os
import socket
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from evaluator.service import canonical, digest
from evaluator.client import verify_evaluation_response


pytestmark = pytest.mark.skipif(os.environ.get("TASKMINT_LINUX_IDENTITY_TESTS") != "1",
                                reason="requires Linux root and dedicated evaluator/controller/selection UIDs")


def as_user(user, args, *, env=None, check=True):
    command = ["runuser", "-u", user, "--"]
    if env is not None:
        command += ["env", *[f"{key}={value}" for key, value in env.items()]]
    command += list(args)
    result = subprocess.run(command, text=True, capture_output=True, check=False,
                            cwd=env.get("PYTHONPATH") if env else None)
    if check and result.returncode:
        raise AssertionError(f"Process under {user} failed ({result.returncode}): {result.stderr}\n{result.stdout}")
    return result


def test_real_linux_identity_boundary_and_one_use_evaluation(request, monkeypatch):
    import pwd
    assert sys.platform.startswith("linux") and os.geteuid() == 0
    identities = {name: pwd.getpwnam(name) for name in ("taskmint-evaluator", "taskmint-controller", "taskmint-selection")}
    evaluator_uid, evaluator_gid = identities["taskmint-evaluator"].pw_uid, identities["taskmint-evaluator"].pw_gid
    selection_uid, selection_gid = identities["taskmint-selection"].pw_uid, identities["taskmint-selection"].pw_gid
    assert evaluator_uid == 10003 and selection_uid == 10002 and evaluator_gid != selection_gid
    print(f"OS identities evaluator={evaluator_uid}:{evaluator_gid} selection={selection_uid}:{selection_gid}")
    repo = Path(__file__).resolve().parents[2]
    tmp_path = Path(tempfile.mkdtemp(prefix="taskmint-evaluator-", dir="/tmp"))
    request.addfinalizer(lambda: shutil.rmtree(tmp_path, ignore_errors=True))
    tmp_path.chmod(0o755)
    app_root = tmp_path / "application"
    app_root.mkdir(mode=0o755)
    shutil.copytree(repo / "evaluator", app_root / "evaluator")
    shutil.copytree(repo / "backend", app_root / "backend")
    shutil.copytree(repo / "research", app_root / "research")
    shutil.copytree(repo / "workers", app_root / "workers")
    shutil.copytree(repo / "tests" / "evaluator_boundary", app_root / "evaluator_boundary")
    app_root.chmod(0o755)
    root = tmp_path / "protected"
    root.mkdir(mode=0o700)
    (root / "holdouts").mkdir(mode=0o700)
    subprocess.run(["chown", "-R", f"{evaluator_uid}:{evaluator_gid}", str(root)], check=True)
    os.chmod(tmp_path, 0o755)
    controller_token = "controller-test-secret-" + "x" * 40
    env = {"PATH": os.environ["PATH"], "PYTHONPATH": str(app_root), "TASKMINT_EVALUATOR_ROOT": str(root),
           "TASKMINT_EVALUATOR_CONTROLLER_TOKEN": controller_token, "HOME": "/tmp"}

    x = np.array([[0.], [1.], [2.], [3.]], dtype=np.float64)
    y = np.array([0., 1., 2., 3.])
    meta = {"dataset_id": "fixture-v1", "dataset_sha256": "d" * 64, "task": "regression",
            "classes": 0, "target_mean": 0., "target_scale": 1.}
    input_path = tmp_path / "holdout.npz"
    np.savez_compressed(input_path, x=x, y=y, meta=np.asarray(canonical(meta)))
    os.chmod(input_path, 0o644)
    staged = as_user("taskmint-evaluator", [sys.executable, "-m", "evaluator.admin", "add-holdout", "--file", str(input_path)], env=env)
    info = json.loads(staged.stdout)
    protected_file = Path(info["path"])
    assert root.stat().st_uid == evaluator_uid and root.stat().st_gid == evaluator_gid and root.stat().st_mode & 0o777 == 0o700
    assert (root / "holdouts").stat().st_uid == evaluator_uid and (root / "holdouts").stat().st_gid == evaluator_gid
    assert (root / "holdouts").stat().st_mode & 0o777 == 0o700
    assert protected_file.stat().st_uid == evaluator_uid and protected_file.stat().st_gid == evaluator_gid
    assert protected_file.stat().st_mode & 0o777 == 0o600
    print(f"Protected storage owner/mode root={root.stat().st_uid}:{root.stat().st_gid}/{root.stat().st_mode & 0o777:o} holdouts={(root / 'holdouts').stat().st_uid}:{(root / 'holdouts').stat().st_gid}/{(root / 'holdouts').stat().st_mode & 0o777:o} artifact={protected_file.stat().st_uid}:{protected_file.stat().st_gid}/{protected_file.stat().st_mode & 0o777:o}")
    selection_file = tmp_path / "permitted-selection.json"
    selection_file.write_text(json.dumps({"train_x": [[0.], [1.]], "train_y": [0., 1.],
                                          "validation_x": [[2.]], "validation_y": [2.]}), encoding="utf-8")
    selection_file.chmod(0o644)
    allowed_selection = as_user("taskmint-selection", [sys.executable, "-c",
        "import json,sys; d=json.load(open(sys.argv[1])); assert d['train_y']==[0.0,1.0] and d['validation_y']==[2.0]",
        str(selection_file)])
    assert allowed_selection.returncode == 0

    # Selection UID cannot read or modify private storage or the evaluator ledger.
    denied_read = as_user("taskmint-selection", [sys.executable, "-c", "from pathlib import Path; Path(__import__('sys').argv[1]).read_bytes()", str(protected_file)], check=False)
    denied_write = as_user("taskmint-selection", [sys.executable, "-c", "from pathlib import Path; Path(__import__('sys').argv[1]).write_bytes(b'x')", str(protected_file)], check=False)
    denied_db = as_user("taskmint-selection", [sys.executable, "-c", "from pathlib import Path; Path(__import__('sys').argv[1]).read_bytes()", str(root / "evaluator.sqlite3")], check=False)
    denied_list = as_user("taskmint-selection", [sys.executable, "-c", "import os,sys; os.listdir(sys.argv[1])", str(root / "holdouts")], check=False)
    copy_target = tmp_path / "copied-holdout.npz"
    denied_copy = as_user("taskmint-selection", ["cp", str(protected_file), str(copy_target)], check=False)
    assert denied_read.returncode != 0 and denied_write.returncode != 0 and denied_db.returncode != 0
    assert denied_list.returncode != 0 and denied_copy.returncode != 0 and not copy_target.exists()
    print("PASS: selection UID can read permitted data but OS denies listing, reading, copying, or modifying protected holdout/ledger")
    assert as_user("taskmint-evaluator", [sys.executable, "-c", "from pathlib import Path; assert Path(__import__('sys').argv[1]).read_bytes()", str(protected_file)], env=env).returncode == 0

    artifact = {"format": "taskmint.benchmark-mlp/1", "hidden_activation": "relu",
                "weights": [[[1.]], [[1.]]], "biases": [[0.], [0.]], "classes": None, "temperature": 1.}
    artifact_sha = digest(artifact)
    protocol_sha = "a" * 64
    args = [sys.executable, "-m", "evaluator.admin", "grant", "--session-id", "s1", "--owner-id", "o1",
            "--experiment-id", "e1", "--attempt-id", "a1", "--protocol-sha256", protocol_sha,
            "--dataset-id", info["dataset_id"], "--dataset-sha256", info["dataset_sha256"], "--split-sha256", info["split_sha256"],
            "--artifact-sha256", artifact_sha, "--purpose", "confirmatory"]
    auth = json.loads(as_user("taskmint-evaluator", args, env=env).stdout)
    duplicate_grant = as_user("taskmint-evaluator", args, env=env, check=False)
    assert duplicate_grant.returncode != 0
    payload = {"session_id": "s1", "owner_id": "o1", "experiment_id": "e1", "attempt_id": "a1",
               "protocol_sha256": protocol_sha, "dataset_id": info["dataset_id"], "dataset_sha256": info["dataset_sha256"],
               "split_sha256": info["split_sha256"],
               "artifact": artifact, "artifact_sha256": artifact_sha, "purpose": "confirmatory",
               "expires_at": auth["expires_at"], "authorization_token": auth["authorization_token"]}

    probe = app_root / "evaluator_boundary" / "http_probe.py"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0)); port = sock.getsockname()[1]
    server_env = env | {"TASKMINT_EVALUATOR_ROOT": str(root)}
    server = subprocess.Popen(["runuser", "-u", "taskmint-evaluator", "--", "env", *[f"{k}={v}" for k, v in server_env.items()],
                               sys.executable, "-m", "uvicorn", "evaluator.service:app", "--host", "127.0.0.1", "--port", str(port)],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{port}"

    def controller_post(value, suffix, endpoint="/v1/evaluate"):
        path = tmp_path / f"controller-{suffix}.json"
        path.write_text(json.dumps(value), encoding="utf-8")
        subprocess.run(["chown", "10001:10001", str(path)], check=True)
        path.chmod(0o600)
        output = as_user("taskmint-controller", [sys.executable, str(probe), base + endpoint, "POST", str(path)])
        return json.loads(output.stdout)

    try:
        for _ in range(80):
            try:
                urllib.request.urlopen(base + "/health", timeout=.2).close(); break
            except (OSError, urllib.error.URLError):
                time.sleep(.1)
        else:
            pytest.fail("Evaluator service did not become healthy under its dedicated UID")

        # Only the authenticated controller can transfer protected holdout data;
        # the evaluator process writes the payload into its own private storage.
        api_holdout = {"dataset_id": "controller-staged-v1", "dataset_sha256": "c" * 64,
                       "task": "regression", "classes": 0, "target_mean": 0., "target_scale": 1.,
                       "x": [[0.], [1.], [2.]], "y": [0., 1., 2.],
                       "controller_token": controller_token}
        staged_by_controller = controller_post(api_holdout, "controller-holdout", "/v1/admin/holdouts")
        assert staged_by_controller["status_code"] == 201
        api_holdout_path = root / "holdouts" / (
            f"controller-staged-v1-{staged_by_controller['body']['split_sha256']}.npz")
        assert api_holdout_path.stat().st_uid == evaluator_uid and api_holdout_path.stat().st_mode & 0o777 == 0o600
        denied_api_holdout = as_user("taskmint-selection", [sys.executable, "-c",
            "from pathlib import Path; Path(__import__('sys').argv[1]).read_bytes()",
            str(api_holdout_path)], check=False)
        assert denied_api_holdout.returncode != 0

        # The trusted controller UID, rather than the offline evaluator CLI or
        # selection worker, issues a narrowly scoped grant through authenticated IPC.
        controller_grant = {"session_id": "s-api", "owner_id": "o-api", "experiment_id": "e-api",
                            "attempt_id": "a-api", "protocol_sha256": "f" * 64,
                            "dataset_id": info["dataset_id"], "dataset_sha256": info["dataset_sha256"],
                            "split_sha256": info["split_sha256"], "artifact_sha256": "9" * 64,
                            "purpose": "benchmark_holdout", "ttl_seconds": 300,
                            "controller_token": controller_token}
        issued = controller_post(controller_grant, "controller-grant", "/v1/admin/grants")
        assert issued["status_code"] == 201
        assert issued["body"]["scope"]["attempt_id"] == "a-api"
        assert issued["body"]["scope"]["artifact_sha256"] == "9" * 64
        selection_admin_request = tmp_path / "selection-admin-request.json"
        selection_admin_request.write_text(json.dumps({k: v for k, v in controller_grant.items()
                                                       if k != "controller_token"}), encoding="utf-8")
        subprocess.run(["chown", "10002:10002", str(selection_admin_request)], check=True)
        selection_admin_request.chmod(0o600)
        denied_admin = as_user("taskmint-selection", [sys.executable, str(probe),
            base + "/v1/admin/grants", "POST", str(selection_admin_request)])
        assert json.loads(denied_admin.stdout)["status_code"] == 401
        print("PASS: evaluator grants are issued over authenticated IPC by controller UID only")

        # Request scope, expiration, and artifact bytes are checked before the one-use grant is consumed.
        for field, bad_value in (("session_id", "other-session"), ("owner_id", "other-owner"),
                                 ("experiment_id", "other-experiment"), ("attempt_id", "other-attempt"),
                                 ("protocol_sha256", "b" * 64), ("dataset_id", "other-dataset"),
                                 ("dataset_sha256", "e" * 64),
                                 ("split_sha256", "c" * 64), ("purpose", "benchmark_holdout"), ("expires_at", 0)):
            rejected = controller_post(payload | {field: bad_value}, "scope-" + field)
            assert rejected["status_code"] == 403
        changed_artifact = payload | {"artifact": artifact | {"biases": [[1.], [0.]]}}
        assert controller_post(changed_artifact, "artifact-content")["status_code"] == 422

        # A changed protected array or manifest must invalidate the granted split identity.
        original_bytes = protected_file.read_bytes()
        with np.load(protected_file, allow_pickle=False) as archive:
            changed_y = np.asarray(archive["y"]).copy(); changed_y[0] += 1
            saved_x, saved_meta = np.asarray(archive["x"]), str(archive["meta"].item())
        modified = tmp_path / "modified.npz"
        np.savez_compressed(modified, x=saved_x, y=changed_y, meta=np.asarray(saved_meta))
        modified.chmod(0o600); os.chown(modified, evaluator_uid, evaluator_gid); os.replace(modified, protected_file)
        assert controller_post(payload, "changed-split")["status_code"] == 503
        restored = tmp_path / "restored.npz"
        restored.write_bytes(original_bytes); restored.chmod(0o600); os.chown(restored, evaluator_uid, evaluator_gid); os.replace(restored, protected_file)

        controller_request = tmp_path / "controller-request.json"
        controller_request.write_text(json.dumps(payload), encoding="utf-8")
        subprocess.run(["chown", "10001:10001", str(controller_request)], check=True)
        controller_request.chmod(0o600)
        denied_token = as_user("taskmint-selection", [sys.executable, "-c", "from pathlib import Path; Path(__import__('sys').argv[1]).read_bytes()", str(controller_request)], check=False)
        assert denied_token.returncode != 0
        controlled = as_user("taskmint-controller", [sys.executable, str(probe), base + "/v1/evaluate", "POST", str(controller_request)])
        result = json.loads(controlled.stdout)["body"]
        assert json.loads(controlled.stdout)["status_code"] == 200
        assert result["status"] == "SEALED" and result["result"]["metrics"]["value"] == 0.
        verify_evaluation_response(result, auth["authorization_token"])
        serialized = json.dumps(result)
        assert "holdout_labels" not in serialized and "labels" not in serialized
        assert set(result["result"]["metrics"]) == {"metric", "value", "rmse", "n"}
        assert "[0.0, 1.0, 2.0, 3.0]" not in serialized
        print("PASS: controller UID authenticated evaluation; response contains aggregate metrics only")

        # Duplicate POST returns the sealed summary without reopening test data.
        duplicate = as_user("taskmint-controller", [sys.executable, str(probe), base + "/v1/evaluate", "POST", str(controller_request)])
        duplicate_body = json.loads(duplicate.stdout)["body"]
        assert json.loads(duplicate.stdout)["status_code"] == 200
        assert duplicate_body["replayed"] is True and duplicate_body["result"] == result["result"]
        status_file = tmp_path / "controller-status.json"
        status_file.write_text(json.dumps({"authorization_token": auth["authorization_token"]}), encoding="utf-8")
        subprocess.run(["chown", "10001:10001", str(status_file)], check=True)
        status_file.chmod(0o600)
        status_out = as_user("taskmint-controller", [sys.executable, str(probe), base + "/v1/evaluations/status/a1", "GET", str(status_file)])
        status = json.loads(status_out.stdout)["body"]
        assert status["status"] == "SEALED" and status["result"] == result["result"]
        print("PASS: consumed authorization rejected; scoped status returns saved summary only")

        selection_request = tmp_path / "selection-request.json"
        selection_request.write_text(json.dumps({k: v for k, v in payload.items() if k != "authorization_token"}), encoding="utf-8")
        subprocess.run(["chown", "10002:10002", str(selection_request)], check=True)
        selection_request.chmod(0o600)
        worker = app_root / "evaluator_boundary" / "selection_probe.py"
        probe_out = as_user("taskmint-selection", [sys.executable, str(worker), str(selection_file), str(root / "holdouts"),
            str(protected_file), str(root / "evaluator.sqlite3"), str(controller_request), str(copy_target),
            base + "/v1/evaluate", str(selection_request)])
        observed = json.loads(probe_out.stdout)
        assert observed["permitted_training_read"] is True and observed["permitted_validation_read"] is True
        assert observed["holdout_listing_denied"] is True and observed["holdout_label_read_denied"] is True
        assert observed["holdout_copy_denied"] is True and observed["protected_artifact_modify_denied"] is True
        assert observed["evaluator_ledger_read_denied"] is True and observed["evaluator_capability_read_denied"] is True
        assert observed["unauthenticated_ipc_rejected"] is True
        print("PASS: real selection-side worker process confirms each filesystem and unauthenticated IPC denial")
        denied = as_user("taskmint-selection", [sys.executable, str(probe), base + "/v1/evaluate", "POST", str(selection_request)])
        assert json.loads(denied.stdout)["status_code"] in (401, 422)
        print("PASS: unauthenticated selection process rejected")

        cancelled_args = args.copy()
        cancelled_args[cancelled_args.index("a1")] = "a2"
        cancelled = json.loads(as_user("taskmint-evaluator", cancelled_args, env=env).stdout)
        as_user("taskmint-evaluator", [sys.executable, "-m", "evaluator.admin", "cancel", "--token", cancelled["authorization_token"]], env=env)
        cancelled_request = payload | {"attempt_id": "a2", "authorization_token": cancelled["authorization_token"], "expires_at": cancelled["expires_at"]}
        assert controller_post(cancelled_request, "cancelled")["status_code"] == 403
        print("PASS: forged dataset/split/session/protocol/artifact and cancelled authorization rejected")

        # Exercise the real benchmark dispatch through a distinct UID 10002
        # Docker worker, evaluator UID 10003 service, and trusted host controller.
        from backend.benchmarks import Benchmarks
        from backend.store import Store
        from workers.supervisor import Supervisor

        monkeypatch.setenv("TASKMINT_EVALUATOR_URL", base)
        monkeypatch.setenv("TASKMINT_EVALUATOR_CONTROLLER_TOKEN", controller_token)
        monkeypatch.setenv("TASKMINT_SELECTION_IMAGE", os.environ.get("TASKMINT_SELECTION_IMAGE", "taskmint-selection:ci"))
        benchmark_state = tmp_path / "benchmark-controller-state"
        benchmark_state.mkdir(mode=0o700)
        subprocess.run(["chown", "10001:10001", str(benchmark_state)], check=True)
        benchmark_path = benchmark_state / "benchmark.sqlite3"
        benchmark_store = Store(benchmark_path, owner="benchmark-owner")
        benchmark_store.setup()
        with benchmark_store.conn() as db:
            db.execute("INSERT INTO users(id,email,password,created) VALUES (?,?,?,?)",
                       ("benchmark-owner", "benchmark-owner@example.test", "x", "now"))
        benchmark_jobs = Benchmarks(benchmark_store)
        benchmark = benchmark_jobs.create({"datasets": ["wine"], "seeds": [7],
            "methods": ["original", "finetune"], "trials": 1, "epochs": 2,
            "seconds": 1., "hidden": 8, "metric": "auto", "memory_warmup": False})
        subprocess.run(["chown", "10001:10001", str(benchmark_path)], check=True)
        controller_env = {"PATH": os.environ["PATH"], "PYTHONPATH": str(app_root),
            "TASKMINT_EVALUATOR_URL": base,
            "TASKMINT_EVALUATOR_CONTROLLER_TOKEN": controller_token,
            "TASKMINT_SELECTION_IMAGE": os.environ.get("TASKMINT_SELECTION_IMAGE", "taskmint-selection:ci")}
        dispatch_code = ("import sys; sys.path.insert(0, " + repr(str(app_root)) + "); "
            "from backend.store import Store; from backend.benchmarks import Benchmarks; "
            "from workers.supervisor import Supervisor; s=Store(r'" + str(benchmark_path) + "', owner='benchmark-owner'); "
            "j=Benchmarks(s); job=j.claim(); assert job; Supervisor(s).execute_benchmark(job)")
        controller_run = as_user("taskmint-controller", [sys.executable, "-c", dispatch_code], env=controller_env)
        completed = benchmark_jobs.get(benchmark["id"])
        assert completed["state"] == "completed", completed.get("error")
        assert len(completed["result"]["rows"]) == 2
        assert all(row["evaluation_status"] == "EVALUATED" for row in completed["result"]["rows"])
        assert all(row["evaluation"]["result_signature_verified"] is True for row in completed["result"]["rows"])
        assert all(row["evaluation"]["result"]["experiment_id"] == benchmark["id"]
                   for row in completed["result"]["rows"])
        assert all(row["evaluation"]["result"]["artifact_sha256"] == row["artifact_sha256"]
                   for row in completed["result"]["rows"])
        assert all("test_loss" in row and "test_metrics" in row for row in completed["result"]["rows"])
        assert completed["result"]["evaluation_provenance"]["all_results_authenticated"] is True
        print("PASS: UID 10001 controller dispatched UID 10002 selection worker; UID 10003 evaluator produced signed metrics persisted by the controller")
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill(); server.wait(timeout=5)
