"""Reproducible six-arm comparison; selections are frozen before held-out evaluation."""
from copy import deepcopy
import hashlib
import json
import platform
import sys
from time import monotonic, process_time
from threading import Event, Thread
from uuid import uuid4

import numpy as np
import scipy
import sklearn
import psutil
from threadpoolctl import threadpool_limits

from research.data import DATASETS, load_task
from research.engine import checkpoint, fingerprint, initial_model, predict, select
from research.evaluation import diagnose, interval, loss, paired_proof

PRIMARY_METHODS = ("original", "finetune", "optuna", "random_search", "taskmint_cold", "taskmint_full", "taskmint_no_targeting", "research_intelligence")
METHODS = (*PRIMARY_METHODS, "taskmint_explore", "research_intelligence_phase4", "ri_validation_only",
           "ri_validation_uncertainty", "ri_validation_cost", "ri_validation_exploration")
DEFAULT = {"datasets": list(DATASETS), "seeds": [17, 29, 43, 71, 101], "methods": list(PRIMARY_METHODS),
           "trials": 4, "epochs": 15, "seconds": 15., "hidden": 16, "metric": "auto", "memory_warmup": True}


def measured_rss_call(function):
    """Measure this process's sampled RSS peak while a single benchmark arm runs."""
    process = psutil.Process()
    start = process.memory_info().rss
    peak = [start]
    stop = Event()

    def sample():
        while not stop.wait(.01):
            try:
                peak[0] = max(peak[0], process.memory_info().rss)
            except psutil.Error:
                return

    thread = Thread(target=sample, name="taskmint-rss-sampler", daemon=True)
    thread.start()
    try:
        result = function()
        peak[0] = max(peak[0], process.memory_info().rss)
        return result, {"rss_start_bytes": start, "rss_end_bytes": process.memory_info().rss,
                        "peak_rss_bytes_sampled": peak[0], "rss_sampling_interval_seconds": .01}
    finally:
        stop.set()
        thread.join(timeout=.2)


def validate(config):
    result = {**deepcopy(DEFAULT), **deepcopy(config)}
    if result.get("device", "cpu") not in ("cpu", "cuda"):
        raise ValueError("Device must be cpu or cuda")
    if not result["datasets"] or any(n not in DATASETS for n in result["datasets"]):
        raise ValueError("Choose supported datasets")
    if len(set(result["datasets"])) != len(result["datasets"]) or len(result["datasets"]) > 3:
        raise ValueError("Datasets must be unique")
    if not result["methods"] or any(m not in METHODS for m in result["methods"]):
        raise ValueError("Choose supported methods")
    if len(set(result["methods"])) != len(result["methods"]):
        raise ValueError("Methods must be unique")
    if not result["seeds"] or len(result["seeds"]) > 10 or len(set(result["seeds"])) != len(result["seeds"]):
        raise ValueError("Provide 1РІР‚вЂњ10 unique seeds")
    if any(not isinstance(seed, int) or not 0 <= seed < 2**31 - 1 for seed in result["seeds"]):
        raise ValueError("Seeds must be nonnegative bounded integers")
    for name, lower, upper in (("trials", 1, 12), ("epochs", 1, 100), ("hidden", 4, 64)):
        if not isinstance(result[name], int) or not lower <= result[name] <= upper:
            raise ValueError(f"Invalid {name}")
    if not isinstance(result["seconds"], (float, int)) or not .05 <= result["seconds"] <= 120:
        raise ValueError("Seconds must be between .05 and 120")
    if result["metric"] not in ("auto", "mae", "rmse", "log_loss", "error_rate"):
        raise ValueError("Unsupported metric")
    for name in result["datasets"]:
        metric_for(result, DATASETS[name][0])
    return result


def metric_for(config, task):
    metric = config["metric"]
    if metric == "auto":
        return "mae" if task == "regression" else "log_loss"
    if metric not in (("mae", "rmse") if task == "regression" else ("log_loss", "error_rate")):
        raise ValueError("Selected metric is incompatible with one or more dataset tasks")
    return metric


def cases_for(name, data, method, selected, seed):
    return [{"dataset": name, "dataset_fingerprint": data.fingerprint, "task": data.task,
             "model_type": "torch_mlp_relu" if hasattr(selected["model"], "gpu_training_seconds") else "sklearn_mlp_relu", "features": len(data.features), "rows": len(data.x),
             "pattern": selected["diagnostics"]["pattern"], "initial_validation_loss": selected["diagnostics"]["baseline"],
             "hypothesis": trial["reason"], "params": trial["params"], "validation_gain": trial["validation_gain"],
             "cpu_seconds": trial["cpu_seconds"], "wall_seconds": trial["wall_seconds"], "epochs": trial["epochs"],
             "success": trial["validation_gain"] > 0, "seed": seed, "method": method}
            for trial in selected["trials"]]


def summarize(rows):
    comparisons = []
    for dataset in sorted({r["dataset"] for r in rows}):
        part = [r for r in rows if r["dataset"] == dataset]
        for method in sorted({r["method"] for r in part}):
            target = [r for r in part if r["method"] == method]
            row = {"dataset": dataset, "method": method, "metric": target[0]["metric"],
                   "test_loss": interval([r["test_loss"] for r in target]),
                   "cpu_seconds": interval([r["costs"]["cpu_seconds"] for r in target]),
                   "mean_training_runs": float(np.mean([r["costs"]["training_runs"] for r in target])),
                   "failed_experiments": sum(r["failed_experiments"] for r in target), "contrasts": {}}
            for reference in ("original", "optuna", "random_search", "taskmint_cold", "taskmint_no_targeting"):
                if reference == method:
                    continue
                pairs = [(r, next((b for b in part if b["seed"] == r["seed"] and b["method"] == reference), None)) for r in target]
                pairs = [(a, b) for a, b in pairs if b is not None]
                if not pairs:
                    continue
                estimate = interval([b["test_loss"] - a["test_loss"] for a, b in pairs])
                if estimate["n"] < 5:
                    conclusion = "preliminary_fewer_than_five_seeds"
                elif estimate["low"] is not None and estimate["low"] > 0:
                    conclusion = "conditional_seed_interval_favors_method_not_general_superiority"
                elif estimate["high"] is not None and estimate["high"] < 0:
                    conclusion = "conditional_seed_interval_favors_reference"
                else:
                    conclusion = "no_clear_advantage"
                row["contrasts"][reference] = {**estimate, "positive_means": "method_has_lower_test_loss",
                                               "conclusion": conclusion, "multiple_contrasts": "exploratory_no_familywise_seed_claim"}
            comparisons.append(row)
    return comparisons


def run_benchmark(config, memory=None, emit=lambda event: None):
    """Compatibility guard: local holdout evaluation is no longer supported."""
    raise RuntimeError("Local holdout evaluation has been removed. Use the authenticated independent evaluator lifecycle.")


def run_selection_benchmark(config, load_selection, memory=None, emit=lambda event: None):
    """Train and freeze candidates from selection-only bundles; never evaluates holdout.

    `load_selection` is expected to read a controller-prepared strict bundle.
    The returned candidates remain PENDING until a trusted controller evaluates
    each artifact and persists evaluator-authenticated results.
    """
    config = validate(config)
    if not callable(load_selection):
        raise ValueError("A controller-prepared selection bundle loader is required")
    if config.get("device", "cpu") != "cpu":
        raise ValueError("The restricted selection worker currently supports CPU execution only")
    initializer = initial_model
    cuda = False
    cuda_environment = {}
    if cuda:
        from research.torch_engine import ensure_cuda, initial_model as torch_initializer
        torch = ensure_cuda()
        initializer = torch_initializer
        cuda_environment = {"torch": torch.__version__, "cuda_runtime": torch.version.cuda,
                            "gpu": torch.cuda.get_device_name(0),
                            "gpu_timing_scope": "synchronized CUDA training epoch wall"}
    started, cpu_started = monotonic(), process_time()
    incoming = deepcopy(memory or [])
    rows, memory_cases, manifests, donor_costs, donors = [], [], [], [], []
    common_gpu_seconds = 0.
    with threadpool_limits(limits=1):
        if config["memory_warmup"] and any(m in config["methods"] for m in ("taskmint_full", "taskmint_explore")):
            for name in config["datasets"]:
                warm_started, warm_cpu = monotonic(), process_time()
                data = load_selection(name, config["seeds"][0])
                baseline = initializer(data, config["seeds"][0], config["hidden"])
                emit({"type": "donor_started", "dataset": name, "seed": config["seeds"][0]})
                donor = select("taskmint_cold", baseline, data, metric_for(config, data.task), config, [],
                               config["seeds"][0], lambda event: emit({**event, "phase": "donor", "dataset": name}))
                donors.extend(cases_for(name, data, "taskmint_cold_donor", donor, config["seeds"][0]))
                donor_costs.append({"dataset": name, "wall_seconds": monotonic() - warm_started,
                                    "cpu_seconds": process_time() - warm_cpu,
                                    "training_runs": donor["costs"]["training_runs"],
                                    "epochs": donor["costs"]["epochs"]})
        frozen_memory = incoming + donors
        for name in config["datasets"]:
            for seed in config["seeds"]:
                setup_started, setup_cpu = monotonic(), process_time()
                data = load_selection(name, seed)
                metric = metric_for(config, data.task)
                baseline = initializer(data, seed, config["hidden"])
                initial_sha = fingerprint(baseline)
                common_cost = {"wall_seconds": monotonic() - setup_started,
                               "cpu_seconds": process_time() - setup_cpu,
                               "gpu_seconds": getattr(baseline, "gpu_training_seconds", 0),
                               "initial_training_epochs": 6, "initial_training_runs": 1,
                               "preprocessing_included": True}
                common_gpu_seconds += common_cost["gpu_seconds"]
                manifests.append({"dataset": name, "dataset_fingerprint": data.fingerprint,
                                  "seed": seed, "features": len(data.features), "selection_rows": len(data.x),
                                  "calibration_rows": len(data.calibration_x), "validation_rows": len(data.validation_x),
                                  "task": data.task, "preprocessing_target_mean": data.target_mean,
                                  "preprocessing_target_scale": data.target_scale})
                selected = []
                order = list(config["methods"])
                rotation = seed % len(order)
                for method in order[rotation:] + order[:rotation]:
                    emit({"type": "arm_started", "dataset": name, "seed": seed, "method": method})
                    selection, memory_cost = measured_rss_call(lambda: select(
                        method, baseline, data, metric, config, frozen_memory, seed,
                        lambda event, m=method: emit({**event, "dataset": name, "seed": seed, "method": m})))
                    selection["costs"].update(memory_cost)
                    selected.append((method, selection))
                    memory_cases.extend(cases_for(name, data, method, selection, seed))
                emit({"type": "selection_frozen", "dataset": name, "seed": seed,
                      "methods": [method for method, _ in selected]})
                for method, selection in selected:
                    artifact = {**checkpoint(selection["model"]), "temperature": selection["temperature"]}
                    artifact_bytes = json.dumps(artifact, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
                    candidate_id = uuid4().hex
                    row = {"candidate_id": candidate_id, "dataset": name, "task": data.task,
                           "dataset_fingerprint": data.fingerprint, "seed": seed, "method": method,
                           "metric": metric, "evaluation_status": "PENDING",
                           "artifact_sha256": hashlib.sha256(artifact_bytes).hexdigest(),
                           "initial_checkpoint_sha256": initial_sha, "common_setup_costs": common_cost,
                           **{k: v for k, v in selection.items() if k not in ("model", "temperature")},
                           "checkpoint": artifact,
                           "costs": selection["costs"]}
                    rows.append(row)
                    emit({"type": "candidate_frozen", "dataset": name, "seed": seed,
                          "method": method, "candidate_id": candidate_id,
                          "artifact_sha256": row["artifact_sha256"],
                          "validation_loss": row["validation_loss"]})
    import optuna
    return {"id": uuid4().hex, "status": "SELECTION_COMPLETE", "protocol": "taskmint.research-selection/1",
            "config": config, "rows": rows, "memory_cases": donors + memory_cases,
            "dataset_manifests": manifests, "donor_costs": donor_costs,
            "total_costs": {"wall_seconds": monotonic() - started, "cpu_seconds": process_time() - cpu_started,
                            "gpu_seconds": common_gpu_seconds + sum(r["costs"].get("gpu_seconds", 0) for r in rows)},
            "environment": {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
                            "sklearn": sklearn.__version__, "optuna": optuna.__version__,
                            "platform": platform.platform(), "device": "cuda" if cuda else "cpu",
                            "threads": 1, **cuda_environment}}
