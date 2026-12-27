"""Equal-checkpoint incremental MLP experiments and validation-only selection."""
from copy import deepcopy
import hashlib
import json
from time import monotonic, process_time

import numpy as np
from scipy.special import softmax
from sklearn.neural_network import MLPClassifier, MLPRegressor

from research.evaluation import diagnose, loss
from research.memory import similar_cases

SEARCH = [
    {"lr": lr, "decay": decay, "batch": batch, "weighting": weighting,
     "selection": selection, "calibration": calibration}
    for lr in (.0005, .003, .015)
    for decay in (.0001, .02)
    for batch in (32, 64)
    for weighting, selection in (("uniform", 1.), ("residual", 1.), ("balanced", 1.), ("uniform", .75))
    for calibration in (False, True)
]
FIXED = {"lr": .003, "decay": .0001, "batch": 64, "weighting": "uniform", "selection": 1., "calibration": False}


def key(params):
    return json.dumps(params, sort_keys=True)


def checkpoint(model):
    return {"format": "taskmint.benchmark-mlp/1", "hidden_activation": "relu",
            "weights": [a.tolist() for a in model.coefs_], "biases": [a.tolist() for a in model.intercepts_],
            "classes": model.classes_.tolist() if hasattr(model, "classes_") else None}


def fingerprint(model):
    return hashlib.sha256(json.dumps(checkpoint(model), sort_keys=True).encode()).hexdigest()


def predict(model, x, data, temperature=1.):
    if data.task == "regression":
        return model.predict(x) * data.target_scale + data.target_mean
    p = model.predict_proba(x)
    return softmax(np.log(np.clip(p, 1e-12, 1)) / temperature, axis=1)


def initial_model(data, seed, hidden):
    model_type = MLPClassifier if data.task == "classification" else MLPRegressor
    model = model_type(hidden_layer_sizes=(hidden,), activation="relu", solver="adam", alpha=.0001,
                       learning_rate_init=.003, batch_size=64, random_state=seed, max_iter=1,
                       shuffle=True, early_stopping=False)
    y = data.y if data.task == "classification" else (data.y - data.target_mean) / data.target_scale
    for _ in range(6):
        if data.task == "classification":
            model.partial_fit(data.x, y, classes=np.arange(data.classes))
        else:
            model.partial_fit(data.x, y)
    return model


def diagnostic(data, baseline, metric):
    predicted = predict(baseline, data.validation_x, data)
    details = diagnose(data.validation_y, predicted, data.task)
    # Data-defined feature groups, threshold learned solely from training features.
    threshold = float(np.median(data.x[:, 0]))
    groups = data.validation_x[:, 0] > threshold
    slices = [{"group": name, "rows": int(mask.sum()),
               "loss": loss(data.validation_y[mask], predicted[mask], metric)}
              for name, mask in (("feature_0_low", ~groups), ("feature_0_high", groups)) if mask.any()]
    gap = max(s["loss"] for s in slices) / max(min(s["loss"] for s in slices), 1e-12)
    pattern = "slice_gap" if gap > 1.4 and min(s["rows"] for s in slices) >= 12 else "global_error"
    details.update({"baseline": loss(data.validation_y, predicted, metric), "pattern": pattern,
                    "slices": slices, "group_feature": data.features[0], "group_threshold_standardized": threshold,
                    "interpretation": "Descriptive associations, not causal effects; adaptive validation reuse can overfit.",
                    "invariance_checks": "Not run: no label-preserving intervention is established for these clinical/chemical inputs."})
    return details


def hypotheses(data, diag):
    return [
        {"id": "rate", "claim": "A different learning rate improves optimization from the common checkpoint.",
         "evidence": "Short initial training; evaluate low and high rates with fixed validation.", "priority": 2.},
        {"id": "regularization", "claim": "Stronger weight decay reduces validation error.",
         "evidence": "Finite training sample; not assumed to be the cause of errors.", "priority": 1.},
        {"id": "targeting", "claim": "Bounded emphasis on training residuals or classes repairs weak slices.",
         "evidence": diag["pattern"], "priority": 2. if diag["pattern"] == "slice_gap" else .5},
        {"id": "calibration", "claim": "Temperature scaling on a separate calibration fold improves log loss.",
         "evidence": "Classification probability calibration" if data.task == "classification" else "Not applicable to regression",
         "priority": 1.5 if data.task == "classification" else 0.},
    ]


def rank_candidates(candidates, data, diag, prior, history):
    """Transparent finite heuristic plus validation reward/cost updating; no trained AI."""
    ranked = []
    for params in candidates:
        priority = 2. if params["lr"] == .003 else 1.6 if params["lr"] == .015 else 1.
        priority += .3 if params["batch"] == 64 else 0.
        priority += .4 if params["decay"] == .02 else 0.
        targeted = params["weighting"] != "uniform" or params["selection"] < 1
        priority += (1.1 if diag["pattern"] == "slice_gap" else -.4) if targeted else 0.
        priority += .2 if params["calibration"] and data.task == "classification" else 0.
        matched = [case for case in prior if key(case["params"]) == key(params)]
        for case in matched:
            normalized = case["validation_gain"] / max(abs(case.get("initial_validation_loss", 1)), 1e-8)
            priority += 1.5 * case["similarity"] * float(np.tanh(normalized * 4))
        # Learn whether a family pays off within the current search; failed families lose priority.
        related = [trial for trial in history if trial["params"]["weighting"] == params["weighting"]
                   and trial["params"]["lr"] == params["lr"]]
        if related:
            relative = np.mean([r["validation_gain"] / max(abs(diag["baseline"]), 1e-8) for r in related])
            priority += float(np.tanh(relative * 5)) - .2 * len(related)
        estimated = len(data.x) * (1 if params["selection"] == 1 else .75) / params["batch"]
        priority -= .04 * np.log1p(estimated)
        ranked.append((priority, key(params), params))
    return [item[2] for item in sorted(ranked, key=lambda item: (-item[0], item[1]))]


def train_trial(baseline, data, params, epochs, metric, seed, wall_deadline, cpu_deadline, emit):
    model = deepcopy(baseline)
    model.set_params(learning_rate_init=params["lr"], alpha=params["decay"], batch_size=params["batch"],
                     random_state=np.random.RandomState(seed + 100))
    # Reset Adam moments for every arm/trial while retaining identical initial weights.
    if hasattr(model, "_optimizer"):
        del model._optimizer
    start, cpu = monotonic(), process_time()
    raw_prediction = predict(baseline, data.x, data)
    if data.task == "regression":
        errors = np.abs(raw_prediction - data.y)
    else:
        errors = 1 - raw_prediction[np.arange(len(data.y)), data.y.astype(int)]
    indices = np.arange(len(data.y))
    if params["selection"] < 1:
        # Retain half uniformly and fill the remaining quota with high-residual examples.
        rng = np.random.default_rng(seed + 200)
        uniform = rng.choice(indices, max(1, len(indices) // 2), replace=False)
        ranked = np.argsort(-errors, kind="stable")
        extra = [i for i in ranked if i not in set(uniform)]
        indices = np.sort(np.r_[uniform, extra[:max(0, int(len(indices) * params["selection"]) - len(uniform))]])
    weight = np.ones(len(data.y))
    if params["weighting"] == "residual":
        weight = np.clip(errors / max(float(errors.mean()), 1e-8), .5, 3.)
    elif params["weighting"] == "balanced":
        if data.task == "classification":
            _, inverse, counts = np.unique(data.y, return_inverse=True, return_counts=True)
        else:
            _, inverse, counts = np.unique(data.x[:, 0] > np.median(data.x[:, 0]), return_inverse=True, return_counts=True)
        weight = np.clip(len(data.y) / (len(counts) * counts[inverse]), .5, 3.)
    target = data.y if data.task == "classification" else (data.y - data.target_mean) / data.target_scale
    best, best_loss, best_epoch = deepcopy(model), loss(data.validation_y, predict(model, data.validation_x, data), metric), 0
    completed, samples = 0, 0
    for epoch in range(1, epochs + 1):
        if monotonic() >= wall_deadline or process_time() >= cpu_deadline:
            break
        model.partial_fit(data.x[indices], target[indices], sample_weight=weight[indices])
        completed, samples = epoch, samples + len(indices)
        value = loss(data.validation_y, predict(model, data.validation_x, data), metric)
        emit({"type": "epoch", "epoch": epoch, "validation_loss": value})
        if value < best_loss - 1e-12:
            best, best_loss, best_epoch = deepcopy(model), value, epoch
        if epoch - best_epoch >= 6:
            break
    temperature = 1.
    if params["calibration"] and data.task == "classification":
        # Fit temperature using the reserved calibration fold; validation only selects acceptance.
        p = best.predict_proba(data.calibration_x)
        temperatures = (.5, .75, 1., 1.5, 2.)
        fitted = min(temperatures, key=lambda temp: loss(data.calibration_y,
                     softmax(np.log(np.clip(p, 1e-12, 1)) / temp, axis=1), "log_loss"))
        if monotonic() < wall_deadline and process_time() < cpu_deadline:
            calibrated_loss = loss(data.validation_y, predict(best, data.validation_x, data, fitted), metric)
            if calibrated_loss < best_loss:
                temperature, best_loss = fitted, calibrated_loss
    return best, temperature, {"validation_loss": best_loss, "epochs": completed, "samples_seen": samples,
                               "optimizer_steps": completed * int(np.ceil(len(indices) / min(params["batch"], len(indices)))),
                               "best_epoch": best_epoch, "wall_seconds": monotonic() - start,
                               "cpu_seconds": process_time() - cpu, "early_stop": completed < epochs,
                               **({"gpu_seconds": model.gpu_training_seconds - baseline.gpu_training_seconds}
                                  if hasattr(model, "gpu_training_seconds") else {})}


def select(method, baseline, data, metric, config, memory, seed, emit):
    """This boundary has no test arrays, labels, metrics or callbacks."""
    started, cpu_started = monotonic(), process_time()
    wall_deadline, cpu_deadline = started + config["seconds"], cpu_started + config["seconds"]
    diag = diagnostic(data, baseline, metric)
    claims = hypotheses(data, diag)
    prior = similar_cases(memory, data.fingerprint, data.task, len(data.features), len(data.x), diag["pattern"], data.dataset)
    intelligence_methods = ("research_intelligence", "research_intelligence_phase4", "ri_validation_only",
                            "ri_validation_uncertainty", "ri_validation_cost", "ri_validation_exploration")
    if method not in ("taskmint_full", "taskmint_explore", *intelligence_methods):
        prior = []
    candidates = [p for p in SEARCH if (data.task == "classification" or not p["calibration"])
                  and (method != "taskmint_no_targeting" or (p["weighting"] == "uniform" and p["selection"] == 1))]
    best, temperature, best_loss, chosen = deepcopy(baseline), 1., diag["baseline"], None
    trials, used, decision_audit = [], set(), []
    study = None
    random = np.random.default_rng(seed + 500) if method == "random_search" else None
    if method == "optuna":
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=2))
    limit = 0 if method == "original" else 1 if method == "finetune" else config["trials"]
    for trial_number in range(limit):
        if monotonic() >= wall_deadline or process_time() >= cpu_deadline:
            break
        asked = None
        if method == "finetune":
            params, reason = dict(FIXED), "Precommitted fixed settings, one continuous training run."
        elif study is not None:
            asked = study.ask()
            params = {"lr": asked.suggest_categorical("lr", [.0005, .003, .015]),
                      "decay": asked.suggest_categorical("decay", [.0001, .02]),
                      "batch": asked.suggest_categorical("batch", [32, 64])}
            targeted = asked.suggest_categorical("data_policy", ["uniform", "residual", "balanced", "selection"])
            params.update(weighting="uniform" if targeted == "selection" else targeted,
                          selection=.75 if targeted == "selection" else 1.,
                          calibration=asked.suggest_categorical("calibration", [False, True]) if data.task == "classification" else False)
            reason = "Seeded Optuna TPE over the same admissible learning/data/calibration parameters."
        elif random is not None:
            available = [p for p in candidates if key(p) not in used]
            if not available:
                break
            params = available[int(random.integers(0, len(available)))]
            reason = "Uniform random draw without replacement from the same admissible parameter set; seeded before test evaluation."
        elif method in intelligence_methods:
            remaining = max(0., min(wall_deadline - monotonic(), cpu_deadline - process_time()))
            excluded = [json.dumps(p, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False) for p in candidates if key(p) in used]
            if method == "research_intelligence_phase4":
                from research.intelligence_phase4 import choose_next
                decision = choose_next(candidates, [*prior, *trials], remaining, seed + trial_number, excluded)
            else:
                from research.intelligence import choose_next
                variant = {"ri_validation_only": "validation_only", "ri_validation_uncertainty": "validation_uncertainty",
                           "ri_validation_cost": "validation_cost", "ri_validation_exploration": "validation_exploration"}.get(method, "full")
                decision = choose_next(candidates, [*prior, *trials], remaining, seed + trial_number, excluded, variant=variant)
            if decision["chosen"] is None:
                decision_audit.append(decision)
                break
            params = decision["chosen"]
            reason = decision["rationale"]
            decision["decision_id"] = __import__("hashlib").sha256(
                f"{seed}:{trial_number}:{decision['memory_digest']}:{decision['selected_key']}".encode()).hexdigest()
            decision_audit.append(decision)
            emit({"type": "research_decision", "decision": decision})
        else:
            available = [p for p in candidates if key(p) not in used]
            if not available:
                break
            coverage = method == "taskmint_explore" and trial_number < 3
            if coverage:
                # Post-primary exploratory policy, declared before follow-up test evaluation.
                required_rate = (.003, .015, .0005)[trial_number]
                available = [p for p in available if p["lr"] == required_rate]
            params = rank_candidates(available, data, diag, prior, trials)[0]
            reason = "Validation diagnostic heuristic; similarity-weighted donor outcomes, observed validation-gain update and expected sample/batch cost penalty." if prior else "Validation diagnostic heuristic updated by preceding trial outcomes; no matching donor memory."
            if coverage:
                reason = f"Precommitted learning-rate family coverage ({trial_number + 1}/3); " + reason
        used.add(key(params))
        emit({"type": "trial_started", "trial": trial_number + 1, "params": params, "reason": reason})
        epochs = config["epochs"] * config["trials"] if method == "finetune" else config["epochs"]
        candidate, fitted_temperature, stats = train_trial(baseline, data, params, epochs, metric, seed,
                                                         wall_deadline, cpu_deadline, emit)
        if asked is not None:
            study.tell(asked, stats["validation_loss"])
        row = {"number": trial_number + 1, "params": dict(params), "reason": reason,
               "initial_checkpoint_sha256": fingerprint(baseline),
               "validation_gain": diag["baseline"] - stats["validation_loss"], **stats,
               "discovery_cpu_seconds": process_time() - cpu_started,
               "discovery_wall_seconds": monotonic() - started}
        trials.append(row)
        emit({"type": "trial_completed", **row})
        if stats["validation_loss"] < best_loss:
            best, temperature, best_loss, chosen = candidate, fitted_temperature, stats["validation_loss"], dict(params)
        if method in intelligence_methods and len(trials) >= 3:
            from research.intelligence import fallback_decision
            fallback = fallback_decision(trials)
            if fallback["fallback"]:
                decision_audit.append({"type": "fallback", **fallback})
                break
    cost = {"wall_seconds": monotonic() - started, "cpu_seconds": process_time() - cpu_started,
            "gpu_seconds": sum(t.get("gpu_seconds", 0.) for t in trials), "training_runs": len(trials), "epochs": sum(t["epochs"] for t in trials),
            "samples_seen": sum(t["samples_seen"] for t in trials), "wall_cap_seconds": config["seconds"],
            "optimizer_steps": sum(t["optimizer_steps"] for t in trials),
            "cpu_cap_seconds": config["seconds"], "epoch_cap": config["epochs"] * config["trials"],
            "trial_cap": config["trials"], "budget_exhausted": monotonic() >= wall_deadline or process_time() >= cpu_deadline,
            "diagnosis_search_selection_included": True}
    return {"model": best, "temperature": temperature, "validation_loss": best_loss, "selected_params": chosen,
            "diagnostics": diag, "hypotheses": claims, "trials": trials, "costs": cost,
            "decision_audit": decision_audit, "memory_matches": len(prior), "failed_experiments": sum(t["validation_gain"] <= 0 for t in trials),
            "first_useful_trial": next((t["number"] for t in trials if t["validation_gain"] > 0), None),
            "first_useful_cpu_seconds": next((t["discovery_cpu_seconds"] for t in trials if t["validation_gain"] > 0), None),
            "first_useful_wall_seconds": next((t["discovery_wall_seconds"] for t in trials if t["validation_gain"] > 0), None)}
