"""Deterministic synthetic benchmarks with deliberately limited baselines."""
import csv
import io
import json

import numpy as np


def synthetic(task):
    rng = np.random.default_rng(2704)
    x = rng.uniform(-2, 2, (900, 3))
    group = np.where(x[:, 0] > .55, "high range", np.where(x[:, 0] < -.55, "low range", "mid range"))
    signal = 1.2 * x[:, 0] + .8 * x[:, 1] ** 2 - .9 * x[:, 2] + .6 * x[:, 0] * x[:, 2]
    if task == "regression":
        y = 55 + 8 * signal + rng.normal(0, .65, len(x))
        baseline = {"target_mean": 55., "target_scale": 8.,
                    "layers": [{"weights": [[1.2], [0.], [-.3]], "bias": [0.]}]}
    elif task == "classification":
        y = (signal + rng.normal(0, .22, len(x)) > 1.2).astype(int)
        baseline = {"layers": [{"weights": [[.65], [0.], [0.]], "bias": [0.]}]}
    else:
        raise ValueError("Unknown demo task")
    features = ["length", "width", "density"]
    model = {"version": "taskmint.mlp/1", "task": task, "features": features,
             "mean": [0.] * 3, "scale": [1.] * 3, **baseline}
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow([*features, "target", "group"])
    for row, target, label in zip(x, y, group):
        writer.writerow([*(f"{value:.7f}" for value in row), f"{target:.7f}", label])
    return json.dumps(model, indent=2).encode(), output.getvalue().encode()
