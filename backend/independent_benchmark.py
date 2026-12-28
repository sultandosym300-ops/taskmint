"""Trusted host controller for selection-only Docker workers and holdout evaluation."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from time import monotonic, sleep, time
from urllib.request import urlopen
from uuid import uuid4

from evaluator.client import EvaluatorClient
from research.data import DATASETS, load_task, save_selection_bundle
from research.runner import summarize


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha256(value):
    return hashlib.sha256(value if isinstance(value, bytes) else canonical(value).encode()).hexdigest()


def _no_test_fields(value):
    forbidden = {"test", "test_x", "test_y", "test_loss", "test_metrics", "test_predictions",
                 "holdout", "holdout_x", "holdout_y"}
    if isinstance(value, dict):
        for key, item in value.items():
            if str(key).lower() in forbidden:
                raise ValueError("Selection worker output contains holdout data or metrics")
            _no_test_fields(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _no_test_fields(item)


class IndependentBenchmarkController:
    """Run a restricted worker, evaluate its artifacts, and persist only verified metrics."""

    def __init__(self, store, jobs, *, stop_event=None):
        self.store = store
        self.jobs = jobs
        self.stop_event = stop_event
        self.evaluator_url = os.environ.get("TASKMINT_EVALUATOR_URL", "http://127.0.0.1:8781")
        self.controller_token = os.environ.get("TASKMINT_EVALUATOR_CONTROLLER_TOKEN", "")
        self.selection_image = os.environ.get("TASKMINT_SELECTION_IMAGE", "taskmint-selection:local")
        self.client = EvaluatorClient(self.evaluator_url)

    def _check_ready(self):
        import os
        if os.name != "posix" or not hasattr(os, "geteuid") or os.geteuid() != 10001:
            raise RuntimeError("Secure benchmark dispatch requires the dedicated Linux controller identity UID 10001")
        if shutil.which("docker") is None:
            raise RuntimeError("Docker is required for the restricted selection worker")
        if len(self.controller_token) < 32:
            raise RuntimeError("TASKMINT_EVALUATOR_CONTROLLER_TOKEN is missing or too short")
        if subprocess.run(["docker", "info"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                          timeout=15, check=False).returncode != 0:
            raise RuntimeError("Docker daemon is unavailable to the trusted controller")
        if subprocess.run(["docker", "image", "inspect", self.selection_image],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                          timeout=15, check=False).returncode != 0:
            raise RuntimeError("Restricted selection image is missing; build workers/selection.Dockerfile")
        try:
            with urlopen(self.evaluator_url.rstrip("/") + "/health", timeout=3) as response:
                health = json.loads(response.read())
            if health.get("status") != "ready" or health.get("service") != "taskmint-independent-evaluator":
                raise RuntimeError("Evaluator readiness response is invalid")
        except Exception as exc:
            raise RuntimeError("Independent evaluator is unavailable or unhealthy") from exc
        smoke = ["docker", "run", "--rm", "--network", "none", "--read-only", "--user", "10002:10002",
                 "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--entrypoint", "python",
                 self.selection_image, "-c",
                 "import os; assert os.geteuid()==10002; import sklearn; from pathlib import Path; "
                 "data=Path(sklearn.__file__).parent/'datasets'/'data'; assert not data.exists(); "
                 "from research.data import load_task; "
                 "exec('try:\\n load_task(\\\"wine\\\",7)\\n raise SystemExit(4)\\nexcept (OSError, ImportError): pass')"]
        check = subprocess.run(smoke, capture_output=True, text=True, timeout=30, check=False)
        if check.returncode != 0:
            detail = (check.stderr + "\n" + check.stdout).strip()[-800:]
            raise RuntimeError("Selection image failed UID or bundled-dataset isolation verification: " + detail)

    def _emit_worker_events(self, event_path, line_count):
        if not event_path.exists():
            return line_count
        raw = event_path.read_bytes()
        lines = raw.split(b"\n")
        if lines and lines[-1] == b"":
            lines.pop()
        elif lines:
            lines.pop()
        lines = [line.decode("utf-8") for line in lines]
        for line in lines[line_count:]:
            event = json.loads(line)
            _no_test_fields(event)
            self.jobs.emit(self.job_id, event)
        return len(lines)

    def run(self, job):
        self.job_id = job["id"]
        self._check_ready()
        config = job["config"]
        if config.get("protocol") in ("autonomy", "platform10", "worlds10", "repair3"):
            raise RuntimeError("This protocol still has a local evaluation path and is blocked from secure dispatch")
        if not config.get("datasets") or not config.get("seeds") or not config.get("methods"):
            raise ValueError("Benchmark configuration is incomplete")
        protocol_sha = sha256({"protocol": "taskmint.research-independent/1", "config": config})
        temporary_root = Path(tempfile.mkdtemp(prefix="taskmint-selection-"))
        inputs = temporary_root / "input"
        outputs = temporary_root / "output"
        inputs.mkdir(mode=0o755)
        outputs.mkdir(mode=0o777)
        container = "taskmint-selection-" + uuid4().hex[:16]
        docker_process = None
        try:
            inputs.chmod(0o755)
            # Only this mount is writable by the worker. Its parent remains
            # controller-private, so other host users cannot traverse the path.
            outputs.chmod(0o777)
            holdout_versions = {}
            manifests = []
            for dataset in config["datasets"]:
                if dataset not in DATASETS:
                    raise ValueError("Unsupported dataset in benchmark protocol")
                for seed in config["seeds"]:
                    task = load_task(dataset, seed)
                    save_selection_bundle(task.selection, inputs / f"{dataset}-{seed}.npz")
                    dataset_id = f"{dataset}-seed-{seed}"
                    holdout = {"dataset_id": dataset_id, "dataset_sha256": task.selection.fingerprint,
                               "task": task.selection.task, "classes": task.selection.classes,
                               "target_mean": task.selection.target_mean, "target_scale": task.selection.target_scale,
                               "x": task.test_x.tolist(), "y": task.test_y.tolist()}
                    staged = self.client.provision_holdout(holdout, self.controller_token)
                    if (staged.get("dataset_id") != dataset_id or
                            staged.get("dataset_sha256") != task.selection.fingerprint or
                            not isinstance(staged.get("split_sha256"), str) or len(staged["split_sha256"]) != 64):
                        raise RuntimeError("Evaluator provisioned a different holdout identity")
                    holdout_versions[(dataset, seed)] = staged["split_sha256"]
                    manifests.append({"dataset": dataset, "dataset_sha256": task.selection.fingerprint,
                                      "split_sha256": staged["split_sha256"], "seed": seed,
                                      "selection_rows": len(task.selection.x),
                                      "calibration_rows": len(task.selection.calibration_x),
                                      "validation_rows": len(task.selection.validation_x)})
            spec = inputs / "spec.json"
            spec.write_text(canonical({"config": config, "memory": job.get("memory_snapshot", [])}), encoding="utf-8")
            spec.chmod(0o644)
            command = ["docker", "run", "--rm", "--name", container, "--network", "none", "--read-only",
                       "--user", "10002:10002", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
                       "--pids-limit", "128", "--memory", str(int(config.get("hard_memory_limit_bytes", 3_000_000_000))),
                       "--cpus", "2", "--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=64m",
                       "--mount", f"type=bind,src={inputs.resolve()},dst=/input,readonly",
                       "--mount", f"type=bind,src={outputs.resolve()},dst=/output",
                       self.selection_image, "--selection", "/input/spec.json", "/output/result.json", "/output/events.ndjson"]
            log_path = outputs / "worker.log"
            with log_path.open("wb") as log_stream:
                docker_process = subprocess.Popen(command, stdout=log_stream, stderr=subprocess.STDOUT)
                allowance = (len(config["datasets"]) * len(config["seeds"]) *
                             (len(config["methods"]) + int(config.get("memory_warmup", False))) *
                             float(config.get("seconds", 15)) + 180)
                deadline = monotonic() + allowance
                event_count = 0
                while docker_process.poll() is None:
                    if (self.stop_event and self.stop_event.is_set()) or self.jobs.state(self.job_id) != "running":
                        subprocess.run(["docker", "stop", "--time", "1", container],
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10, check=False)
                        docker_process.wait(timeout=12)
                        raise InterruptedError("Benchmark was cancelled while selection worker was active")
                    if monotonic() >= deadline:
                        subprocess.run(["docker", "stop", "--time", "1", container],
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10, check=False)
                        docker_process.wait(timeout=12)
                        raise TimeoutError("Restricted selection worker exceeded its wall-clock limit")
                    event_count = self._emit_worker_events(outputs / "events.ndjson", event_count)
                    sleep(.1)
                event_count = self._emit_worker_events(outputs / "events.ndjson", event_count)
                if docker_process.returncode != 0:
                    raise RuntimeError("Restricted selection worker failed; no evaluation result was accepted")
            result_path = outputs / "result.json"
            if not result_path.is_file() or result_path.stat().st_size > 100_000_000:
                raise RuntimeError("Selection worker did not produce a bounded result artifact")
            selection_report = json.loads(result_path.read_text(encoding="utf-8"))
            _no_test_fields(selection_report)
            if selection_report.get("status") != "SELECTION_COMPLETE" or selection_report.get("protocol") != "taskmint.research-selection/1":
                raise RuntimeError("Selection worker result has an unsupported protocol or state")
            rows = selection_report.get("rows")
            expected_rows = len(config["datasets"]) * len(config["seeds"]) * len(config["methods"])
            if not isinstance(rows, list) or len(rows) != expected_rows:
                raise RuntimeError("Selection worker returned an incomplete candidate set")
            expected_candidates = {(dataset, seed, method) for dataset in config["datasets"]
                                   for seed in config["seeds"] for method in config["methods"]}
            observed_candidates = [(row.get("dataset"), row.get("seed"), row.get("method"))
                                   for row in rows if isinstance(row, dict)]
            candidate_ids = [row.get("candidate_id") for row in rows if isinstance(row, dict)]
            if (len(observed_candidates) != len(rows) or set(observed_candidates) != expected_candidates or
                    len(set(observed_candidates)) != expected_rows or
                    any(not isinstance(ident, str) or not ident for ident in candidate_ids) or
                    len(set(candidate_ids)) != expected_rows):
                raise RuntimeError("Selection worker returned duplicate or mismatched candidate identities")
            completed = []
            for row in rows:
                if self.jobs.state(self.job_id) != "running":
                    raise InterruptedError("Benchmark was cancelled before evaluator authorization")
                if (row.get("dataset") not in config["datasets"] or row.get("seed") not in config["seeds"] or
                        row.get("method") not in config["methods"] or row.get("evaluation_status") != "PENDING"):
                    raise RuntimeError("Selection worker candidate is outside the submitted experiment")
                artifact = row.get("checkpoint")
                artifact_sha = sha256(artifact)
                if artifact_sha != row.get("artifact_sha256"):
                    raise RuntimeError("Candidate checkpoint artifact digest mismatch")
                dataset, seed, candidate_id = row["dataset"], row["seed"], row["candidate_id"]
                grant_request = {"session_id": self.job_id, "owner_id": self.store.owner,
                    "experiment_id": self.job_id, "attempt_id": candidate_id,
                    "protocol_sha256": protocol_sha, "dataset_id": f"{dataset}-seed-{seed}",
                    "dataset_sha256": next(m["dataset_sha256"] for m in manifests
                                            if m["dataset"] == dataset and m["seed"] == seed),
                    "split_sha256": holdout_versions[(dataset, seed)], "artifact_sha256": artifact_sha,
                    "purpose": "benchmark_holdout", "ttl_seconds": 900}
                grant = self.client.create_grant(grant_request, self.controller_token)
                if grant.get("scope") != {k: v for k, v in grant_request.items() if k != "ttl_seconds"}:
                    raise RuntimeError("Evaluator returned a grant with mismatched experiment or artifact scope")
                request = {k: v for k, v in grant_request.items() if k != "ttl_seconds"}
                request.update({"artifact": artifact, "expires_at": grant["expires_at"],
                                "authorization_token": grant["authorization_token"]})
                sealed = self.client.evaluate(request)
                evaluation = sealed["result"]
                expected_identity = {"session_id": self.job_id, "owner_id": self.store.owner,
                    "experiment_id": self.job_id, "attempt_id": candidate_id,
                    "protocol_sha256": protocol_sha, "dataset_id": grant_request["dataset_id"],
                    "dataset_sha256": grant_request["dataset_sha256"],
                    "split_sha256": grant_request["split_sha256"], "artifact_sha256": artifact_sha}
                if any(evaluation.get(key) != value for key, value in expected_identity.items()):
                    raise RuntimeError("Evaluator result is not bound to this candidate and experiment")
                metric = row["metric"]
                metrics = evaluation.get("metrics", {})
                metric_value = metrics.get(metric)
                if metric_value is None and metrics.get("metric") == metric:
                    metric_value = metrics.get("value")
                if not isinstance(metric_value, (int, float)):
                    raise RuntimeError("Evaluator omitted the preselected benchmark metric")
                row.update({"evaluation_status": "EVALUATED", "test_loss": float(metric_value),
                            "test_metrics": metrics,
                            "evaluation": {"result": evaluation, "result_sha256": sealed["result_sha256"],
                                           "result_signature_verified": True, "candidate_id": candidate_id,
                                           "protocol_sha256": protocol_sha, "evaluator": "taskmint-independent-evaluator/1",
                                           "evaluated_at": evaluation.get("evaluated_at"),
                                           "grant_token_sha256": evaluation.get("grant_id")}})
                self.jobs.emit(self.job_id, {"type": "arm_evaluated", "dataset": dataset, "seed": seed,
                    "method": row["method"], "validation_loss": row["validation_loss"],
                    "test_loss": row["test_loss"], "evaluation_status": "EVALUATED"})
                completed.append(row)
            selection_report["rows"] = completed
            selection_report["status"] = "EVALUATED"
            selection_report["protocol"] = "taskmint.research-independent/1"
            selection_report["dataset_manifests"] = manifests
            selection_report["comparisons"] = summarize(completed)
            selection_report["benchmark_id"] = self.job_id
            selection_report["evaluation_provenance"] = {"evaluator": "taskmint-independent-evaluator/1",
                "protocol_sha256": protocol_sha, "all_results_authenticated": True,
                "all_artifact_digests_verified": True, "holdout_returned_to_controller": False}
            return selection_report
        finally:
            if docker_process is not None and docker_process.poll() is None:
                subprocess.run(["docker", "stop", "--time", "1", container],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10, check=False)
                docker_process.wait(timeout=12)
            shutil.rmtree(temporary_root, ignore_errors=True)
