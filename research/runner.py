"""Reproducible six-arm comparison; selections are frozen before held-out evaluation."""
from copy import deepcopy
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
    config = validate(config)
    initializer = initial_model
    cuda = config.get("device", "cpu") == "cuda"
    cuda_environment = {}
    if cuda:
        from research.torch_engine import ensure_cuda, initial_model as torch_initializer
        torch = ensure_cuda()
        initializer = torch_initializer
        cuda_environment = {"torch": torch.__version__, "cuda_runtime": torch.version.cuda,
                            "gpu": torch.cuda.get_device_name(0),
                            "gpu_timing_scope": "synchronized CUDA training epoch wall; inference is included in total wall but not separately GPU-timed"}
    started, cpu_started = monotonic(), process_time()
    # A snapshot: no within-run test result can alter recommendations.
    incoming = deepcopy(memory or [])
    rows, memory_cases, manifests, donor_costs = [], [], [], []
    donors = []
    common_gpu_seconds = 0.
    with threadpool_limits(limits=1):
        if config["memory_warmup"] and any(m in config["methods"] for m in ("taskmint_full", "taskmint_explore")):
            for name in config["datasets"]:
                warm_started, warm_cpu = monotonic(), process_time()
                task = load_task(name, config["seeds"][0])
                data = task.selection
                baseline = initializer(data, config["seeds"][0], config["hidden"])
                emit({"type": "donor_started", "dataset": name, "seed": config["seeds"][0], "test_access": False})
                donor = select("taskmint_cold", baseline, data, metric_for(config, data.task), config, [], config["seeds"][0],
                               lambda event: emit({**event, "phase": "donor", "dataset": name}))
                donors.extend(cases_for(name, data, "taskmint_cold_donor", donor, config["seeds"][0]))
                donor_costs.append({"dataset": name, "wall_seconds": monotonic() - warm_started,
                                    "cpu_seconds": process_time() - warm_cpu, "training_runs": donor["costs"]["training_runs"],
                                    "epochs": donor["costs"]["epochs"], "test_evaluations": 0,
                                    **({"gpu_seconds": baseline.gpu_training_seconds + donor["costs"]["gpu_seconds"]} if cuda else {})})
        frozen_memory = incoming + donors
        for name in config["datasets"]:
            for seed in config["seeds"]:
                setup_started, setup_cpu = monotonic(), process_time()
                task = load_task(name, seed)
                data = task.selection
                metric = metric_for(config, data.task)
                baseline = initializer(data, seed, config["hidden"])
                initial_sha = fingerprint(baseline)
                common_cost = {"wall_seconds": monotonic() - setup_started, "cpu_seconds": process_time() - setup_cpu,
                               "gpu_seconds": getattr(baseline, "gpu_training_seconds", 0), "initial_training_epochs": 6, "initial_training_runs": 1,
                               "preprocessing_included": True}
                common_gpu_seconds += common_cost["gpu_seconds"]
                manifests.append(task.manifest)
                selected = []
                # Rotate execution order deterministically to distribute warm-up/ordering effects.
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
                      "methods": [m for m, _ in selected], "test_access_before_freeze": False})
                # Evaluation has no route back into select, donor generation, or frozen_memory.
                before = predict(baseline, task.test_x, data)
                groups = np.where(task.test_x[:, 0] > np.median(data.x[:, 0]), "feature_0_high", "feature_0_low")
                for method, selection in selected:
                    proof_started, proof_cpu = monotonic(), process_time()
                    after = predict(selection["model"], task.test_x, data, selection["temperature"])
                    proof = paired_proof(task.test_y, before, after, metric, groups, seed,
                                         comparisons=max(len(config["methods"]) - 1, 1))
                    row = {"dataset": name, "task": data.task, "seed": seed, "method": method, "metric": metric,
                           "initial_checkpoint_sha256": initial_sha, "common_setup_costs": common_cost,
                           "test_access_before_freeze": False,
                           **{k: v for k, v in selection.items() if k not in ("model", "temperature")},
                           "test_loss": loss(task.test_y, after, metric), "test_metrics": diagnose(task.test_y, after, data.task),
                           "proof": proof, "checkpoint": {**checkpoint(selection["model"]),
                             "temperature": selection["temperature"], "features": list(data.features),
                             "preprocessing": task.manifest["preprocessing"]},
                           "proof_costs": {"wall_seconds": monotonic() - proof_started,
                                           "cpu_seconds": process_time() - proof_cpu, "gpu_seconds": None if cuda else 0}}
                    rows.append(row)
                    emit({"type": "arm_evaluated", "dataset": name, "seed": seed, "method": method,
                          "validation_loss": row["validation_loss"], "test_loss": row["test_loss"], "costs": row["costs"]})
    import optuna
    return {"id": uuid4().hex, "protocol": "taskmint.research/2.0", "config": config, "rows": rows,
            "comparisons": summarize(rows), "memory_cases": donors + memory_cases,
            "dataset_manifests": manifests, "donor_costs": donor_costs,
            "total_costs": {"wall_seconds": monotonic() - started, "cpu_seconds": process_time() - cpu_started,
                            "gpu_seconds": common_gpu_seconds + sum(r["costs"]["gpu_seconds"] for r in rows) + sum(d.get("gpu_seconds", 0) for d in donor_costs)},
            "environment": {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
                            "sklearn": sklearn.__version__, "optuna": optuna.__version__, "platform": platform.platform(),
                            "device": "cuda" if cuda else "cpu", "threads": 1,
                            "engine": "PyTorch MLP, ReLU, Adam" if cuda else "sklearn incremental MLP, ReLU, Adam", **cuda_environment},
            "limitations": [
                "Three small builtin real datasets; five seeds do not establish population-level or cross-domain superiority.",
                "Seed intervals reuse overlapping examples and are conditional/descriptive. Exploratory contrasts are not independent replications.",
                "Architecture is fixed in the primary fairness comparison; architecture search is deliberately excluded.",
                "Temperature calibration uses a reserved training fold. Adaptive validation reuse can still overfit.",
                "No known subject/site grouping or established label-preserving clinical/chemical counterfactual is supplied.",
                "Optional CUDA adapter requires a separately installed compatible PyTorch runtime; GPU counters measure synchronized training epoch wall, not kernel-only or inference time. Binary Torch uses two logits whereas sklearn uses one, so CPU/CUDA are separate backend studies." if cuda else "This run uses the default CPU sklearn engine. GPU time is zero; optional CUDA requires a separately installed compatible PyTorch runtime.",
                "Wall/CPU caps are checked between atomic epochs; an epoch, diagnosis, calibration or search call can overshoot. Report actual costs.",
                "Equal caps and measured training samples/epochs are reported; early stopping and batch size can leave unequal unused work.",
                "Fine-tuning gets one continuous run with the same total epoch ceiling; search methods reset to the common checkpoint each trial.",
                "Memory donor construction is separately charged. Warm-start arm cost excludes this offline cost and must not be read as an end-to-end speed advantage.",
                "Diabetes has no independent same-task donor in this suite. Two classification datasets only make memory transfer preliminary.",
                "Targeting reweights/selects existing training examples; it does not acquire new independently labeled data.",
                "Per-seed proof is Bonferroni-adjusted across arm comparisons; raw seed contrasts remain exploratory.",
            ]}
