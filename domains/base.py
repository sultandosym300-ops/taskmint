"""Shared bounded training and independent single-candidate promotion protocol."""
import hashlib
import json
import time

import numpy as np
from scipy.stats import t


def digest(value):
    if isinstance(value, np.ndarray):
        value = value.tobytes()
    elif not isinstance(value, bytes):
        value = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(value).hexdigest()


def paired_gate(y, before, after, max_regression=.02):
    """One frozen candidate, paired loss interval and observed class guards.

    A conditional split-level claim, never a claim of universal improvement.
    Class guards veto observed loss increases beyond an absolute tolerance;
    they do not certify simultaneous class noninferiority.
    """
    y = np.asarray(y, int)
    rows = np.arange(len(y))
    a = -np.log(np.clip(before[rows, y], 1e-8, 1))
    b = -np.log(np.clip(after[rows, y], 1e-8, 1))
    delta = a - b
    radius = float(t.ppf(.975, len(y) - 1) * delta.std(ddof=1) / np.sqrt(len(y)))
    interval = [float(delta.mean() - radius), float(delta.mean() + radius)]
    guards = []
    for label in np.unique(y):
        mask = y == label
        difference = b[mask] - a[mask]
        # The practical guard also rejects an observed class regression. This
        # does not present an imprecise small slice as certified noninferiority.
        guards.append({"group": str(label), "rows": int(mask.sum()),
                       "loss_delta": float(difference.mean()),
                       "regression": bool(difference.mean() > max_regression),
                       "status": "observed_slice_guard_not_causal_evidence"})
    return {"accepted": bool(interval[0] > 0 and not any(g["regression"] for g in guards)),
            "metric": "log_loss", "baseline": float(a.mean()), "candidate": float(b.mean()),
            "gain": float(delta.mean()), "interval": interval, "confidence": .95,
            "groups": guards, "max_regression": max_regression,
            "protocol": "single_candidate_frozen_before_once_only_test",
            "status": "conditional_on_fixed_split_not_cross_dataset_proof"}


def metrics(y, probabilities):
    return {"accuracy": float(np.mean(probabilities.argmax(1) == y)),
            "log_loss": float(-np.log(np.clip(probabilities[np.arange(len(y)), y], 1e-8, 1)).mean())}


class Budget:
    def __init__(self, seconds):
        self.started = time.perf_counter()
        self.cpu_started = time.process_time()
        self.seconds = min(max(float(seconds), 1), 180)
        self.steps = 0

    def available(self):
        return time.perf_counter() - self.started < self.seconds and time.process_time() - self.cpu_started < self.seconds

    def costs(self):
        return {"wall_seconds": time.perf_counter() - self.started,
                "cpu_seconds": time.process_time() - self.cpu_started,
                "budget_seconds": self.seconds, "training_steps": self.steps,
                "exhausted": not self.available(),
                "granularity": "cooperative_per_batch_parent_process_enforces_hard_limit"}
