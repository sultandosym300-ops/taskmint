"""Optional CUDA backend. Importing the default benchmark does not import Torch."""
from time import perf_counter
import os

import numpy as np


def ensure_cuda():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        import torch
    except (ImportError, OSError) as exc:
        raise RuntimeError("CUDA training requires an optional CUDA-enabled PyTorch installation in TaskMint's Python environment. Install a compatible build from https://pytorch.org/get-started/locally/; no packages are downloaded automatically.") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA training is unavailable in this Python environment. A detected NVIDIA GPU also needs a compatible driver and CUDA-enabled PyTorch build. Choose CPU or install the optional runtime from https://pytorch.org/get-started/locally/.")
    return torch


class TorchMLP:
    """Small sklearn-like adapter used by the existing equal-checkpoint trial loop."""
    def __init__(self, inputs, hidden, classes, task, seed, device="cuda"):
        if device not in ("cpu", "cuda"):
            raise ValueError("Torch device must be cpu or cuda")
        if device == "cuda":
            torch = ensure_cuda()
        else:
            import torch
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        if device == "cuda":
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)
        self.device, self.task = device, task
        self.module = torch.nn.Sequential(torch.nn.Linear(inputs, hidden), torch.nn.ReLU(),
                                          torch.nn.Linear(hidden, classes if task == "classification" else 1)).to(device)
        if task == "classification":
            self.classes_ = np.arange(classes)
        self.learning_rate_init, self.alpha, self.batch_size = .003, .0001, 64
        self.random_state = np.random.RandomState(seed)
        self.gpu_training_seconds = 0.

    @property
    def coefs_(self):
        return [layer.weight.detach().cpu().numpy().T.copy() for layer in self.module if hasattr(layer, "weight")]

    @property
    def intercepts_(self):
        return [layer.bias.detach().cpu().numpy().copy() for layer in self.module if hasattr(layer, "bias")]

    def set_params(self, **params):
        for name, value in params.items():
            if name not in {"learning_rate_init", "alpha", "batch_size", "random_state"}:
                raise ValueError("Unsupported TorchMLP parameter")
            setattr(self, name, value)
        return self

    def partial_fit(self, x, y, sample_weight=None, classes=None):
        import torch
        if self.device == "cuda":
            torch.cuda.synchronize()
        started = perf_counter()
        features = torch.as_tensor(np.asarray(x), dtype=torch.float32, device=self.device)
        labels = torch.as_tensor(np.asarray(y), dtype=torch.long if self.task == "classification" else torch.float32,
                                 device=self.device)
        weights = torch.as_tensor(np.ones(len(y)) if sample_weight is None else sample_weight,
                                  dtype=torch.float32, device=self.device)
        if not hasattr(self, "_optimizer"):
            self._optimizer = torch.optim.Adam(self.module.parameters(), lr=self.learning_rate_init)
        order = self.random_state.permutation(len(y))
        self.module.train()
        for start in range(0, len(y), self.batch_size):
            batch = torch.as_tensor(order[start:start + self.batch_size], device=self.device)
            output = self.module(features[batch])
            errors = (torch.nn.functional.cross_entropy(output, labels[batch], reduction="none")
                      if self.task == "classification" else .5 * (output[:, 0] - labels[batch]) ** 2)
            objective = (errors * weights[batch]).sum() / weights[batch].sum()
            regularizer = sum(layer.weight.square().sum() for layer in self.module if hasattr(layer, "weight"))
            objective = objective + self.alpha * regularizer / (2 * weights[batch].sum())
            self._optimizer.zero_grad()
            objective.backward()
            self._optimizer.step()
        if self.device == "cuda":
            torch.cuda.synchronize()
            self.gpu_training_seconds += perf_counter() - started
        return self

    def _output(self, x):
        import torch
        self.module.eval()
        with torch.no_grad():
            output = self.module(torch.as_tensor(np.asarray(x), dtype=torch.float32, device=self.device))
        return output

    def predict(self, x):
        if self.task == "classification":
            return self.predict_proba(x).argmax(axis=1)
        return self._output(x)[:, 0].cpu().numpy().astype(float)

    def predict_proba(self, x):
        import torch
        return torch.softmax(self._output(x), dim=1).cpu().numpy().astype(float)


def initial_model(data, seed, hidden):
    model = TorchMLP(len(data.features), hidden, data.classes, data.task, seed)
    y = data.y if data.task == "classification" else (data.y - data.target_mean) / data.target_scale
    for _ in range(6):
        model.partial_fit(data.x, y)
    return model
