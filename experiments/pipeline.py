"""Research orchestration. Candidate choice is irrevocable before proof starts."""
from time import monotonic, process_time

import numpy as np
from scipy.special import expit

from adapters.tabular import Layer, prepare
from ml.metrics import acquisition, diagnostic, losses, plan, score
from verifiers.proof import evaluate


def train_candidate(model, training, validation, method, config, emit, checkpoint, deadline):
    rng = np.random.default_rng(config["seed"])
    task, metric = model.task, config["metric"]
    y = training.y
    width = method["width"]
    if width:
        mean, scale = prepare(training.x)
        target_mean, target_scale = (float(y.mean()), float(np.clip(y.std(), 1e-8, 1e10))
                                     ) if task == "regression" else (0., 1.)
        sizes = (len(model.features), width, 1)
        weights = [rng.normal(0, np.sqrt(2 / a), (a, b)) for a, b in zip(sizes, sizes[1:])]
        biases = [np.zeros(b) for b in sizes[1:]]
    else:
        mean, scale = model.mean, model.scale
        target_mean, target_scale = model.target_mean, model.target_scale
        weights = [np.array(layer.weights) for layer in model.layers]
        biases = [np.array(layer.bias) for layer in model.layers]
    x = (training.x - mean) / scale
    target = (y - target_mean) / target_scale
    params = [*weights, *biases]
    first, second = ([np.zeros_like(value) for value in params] for _ in range(2))
    emphasis = np.ones(len(training.y))
    if method["weighted"]:
        _, indices, counts = np.unique(training.groups, return_inverse=True, return_counts=True)
        emphasis = np.clip(len(training.y) / (len(counts) * counts[indices]), .4, 4.)
    base = model.model_copy(update={"mean": list(mean), "scale": list(scale), "target_mean": target_mean,
                                    "target_scale": target_scale})
    best, best_loss, best_epoch = None, float("inf"), 0
    step = 0
    finished = 0
    for epoch in range(1, config["epochs"] + 1):
        permutation = rng.permutation(len(training.y))
        for start in range(0, len(training.y), 64):
            if monotonic() >= deadline:
                raise TimeoutError("Research time budget exhausted")
            batch = permutation[start:start + 64]
            activations = [x[batch]]
            for index, (w, b) in enumerate(zip(weights, biases)):
                z = activations[-1] @ w + b
                activations.append(np.maximum(z, 0) if index < len(weights) - 1 else z)
            output = activations[-1][:, 0]
            predicted = expit(output) if task == "classification" else output
            delta = np.clip(predicted - target[batch], -6, 6) * emphasis[batch] / len(batch)
            delta = delta[:, None]
            dw, db = [], []
            for index in reversed(range(len(weights))):
                dw.insert(0, activations[index].T @ delta + method["decay"] * weights[index])
                db.insert(0, delta.sum(axis=0))
                delta = (delta @ weights[index].T) * (activations[index] > 0)
            step += 1
            for index, (value, grad) in enumerate(zip(params, [*dw, *db])):
                grad = np.clip(grad, -10, 10)
                first[index] = .9 * first[index] + .1 * grad
                second[index] = .999 * second[index] + .001 * grad**2
                value -= method["lr"] * (first[index] / (1 - .9**step)) / (
                    np.sqrt(second[index] / (1 - .999**step)) + 1e-8
                )
        candidate = base.model_copy(update={"layers": [Layer(weights=w.tolist(), bias=b.tolist())
                                                       for w, b in zip(weights, biases)]})
        prediction = candidate.predict(validation.x)
        value = float(score(losses(validation.y, prediction, metric), metric))
        finished = epoch
        emit({"type": "epoch", "method": method["id"], "epoch": epoch, "loss": value})
        if value < best_loss - 1e-8:
            best, best_loss, best_epoch = candidate, value, epoch
            checkpoint(method["id"], best)
        if epoch - best_epoch >= 8:
            break
    return best, best_loss, best_epoch, finished


def research(model, data, config, memory, emit, checkpoint=lambda *_: None):
    start, cpu_start = monotonic(), process_time()
    deadline = start + config["seconds"]
    train_indices, val_indices, test_indices = data.split()
    training = data.partition(train_indices)
    validation = data.partition(val_indices)
    metric = config["metric"]
    diag = diagnostic(validation.y, model.predict(validation.x), validation.groups, metric)
    diag["acquisition"] = acquisition(diag, training.groups)
    parameters = sum(len(layer.bias) * (len(layer.weights) + 1) for layer in model.layers)
    methods = plan(model.task, diag, memory, metric, config["seconds"],
                   len(model.features), parameters)[:config["trials"]]
    emit({"type": "diagnostics", "diagnostics": diag, "plan": methods})
    best, best_loss, selected = None, float("inf"), None
    trials = []
    for method in methods:
        trial_start, trial_cpu = monotonic(), process_time()
        emit({"type": "trial", "method": method["id"]})
        candidate, value, epoch, finished = train_candidate(
            model, training, validation, method, config, emit, checkpoint, deadline
        )
        row = {"method": method["id"], "state": "complete", "validation_loss": value,
               "validation_gain": diag["baseline"] - value, "best_epoch": epoch,
               "epochs": finished, "early_stop": finished < config["epochs"],
               "wall_seconds": round(monotonic() - trial_start, 4),
               "cpu_seconds": round(process_time() - trial_cpu, 4)}
        trials.append(row)
        emit({"type": "trial_complete", **row})
        if value < best_loss:
            best, best_loss, selected = candidate, value, method["id"]
    if monotonic() >= deadline:
        raise TimeoutError("Research time budget exhausted before proof")
    emit({"type": "proof", "selected": selected})
    proof = evaluate(model, best, data.partition(test_indices), metric, config["tolerance"], config["seed"])
    if monotonic() >= deadline:
        raise TimeoutError("Research time budget exhausted during proof")
    return {"diagnostics": diag, "plan": methods, "trials": trials, "proof": proof,
            "chosen_method": selected, "candidate": best.model_dump() if proof["accepted"] else None,
            "wall_seconds": round(monotonic() - start, 4),
            "cpu_seconds": round(process_time() - cpu_start, 4), "seed": config["seed"],
            "split": {"train": len(training.y), "validation": len(val_indices), "test": len(test_indices)}}
