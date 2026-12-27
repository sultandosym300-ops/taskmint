import json
import numpy as np
class Controller:
    def __init__(self, path="policy.json"):
        with open(path, encoding="utf-8") as source: state=json.load(source)
        if state["format"] != "sb3-linear-gaussian-ppo-v1": raise ValueError("Invalid format")
        self.weight=np.asarray(state["action_weight"],dtype=float)
        self.bias=np.asarray(state["action_bias"],dtype=float)
        if self.weight.shape!=(2,16) or self.bias.shape!=(2,) or not np.isfinite(self.weight).all() or not np.isfinite(self.bias).all(): raise ValueError("Invalid numeric weights")
    def predict(self, observation):
        obs=np.asarray(observation,dtype=float)
        if obs.shape!=(16,) or not np.isfinite(obs).all(): raise ValueError("Expected 16 finite sensor values")
        return np.clip(self.weight@obs+self.bias,-1,1).tolist()
