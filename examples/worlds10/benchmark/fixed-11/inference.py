"""Standalone TaskMint controller. Requires only numpy; no TaskMint import."""
import json
import numpy as np

class Controller:
    def __init__(self, path="policy.json"):
        with open(path, encoding="utf-8") as source:
            policy = json.load(source)
        if policy["format"] != "taskmint-linear-gaussian-ppo-v1":
            raise ValueError("Unsupported policy format")
        self.weights = np.asarray(policy["weights"], dtype=float)
        if self.weights.shape != (2,16) or not np.isfinite(self.weights).all():
            raise ValueError("Invalid controller")

    def predict(self, observation):
        observation = np.asarray(observation, dtype=float)
        if observation.shape != (16,) or not np.isfinite(observation).all():
            raise ValueError("Expected 16 finite sensor values; see policy.json observation order")
        return np.tanh(self.weights @ observation).tolist()
