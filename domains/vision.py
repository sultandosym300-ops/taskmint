"""Real sklearn Digits CNN, with a safe, fixed architecture checkpoint format."""
import copy
import json

import numpy as np

from .base import Budget, digest, metrics, paired_gate


def runtime():
    try:
        import torch
        from safetensors.torch import load, save
    except ImportError as exc:
        raise RuntimeError("Optional deep runtime missing; install requirements-deep.txt") from exc
    torch.set_num_threads(1)
    return torch, load, save


class VisionAdapter:
    architecture = "taskmint.digits-cnn/1"

    def __init__(self, seed=0):
        torch, _, _ = runtime()
        torch.manual_seed(seed)

        class CNN(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1 = torch.nn.Conv2d(1, 8, 3, padding=1)
                self.conv2 = torch.nn.Conv2d(8, 16, 3, padding=1)
                self.head = torch.nn.Linear(16 * 2 * 2, 10)

            def forward(self, x):
                x = torch.nn.functional.max_pool2d(torch.relu(self.conv1(x)), 2)
                x = torch.nn.functional.max_pool2d(torch.relu(self.conv2(x)), 2)
                return self.head(x.flatten(1))

        self.model = CNN().cpu()

    def manifest_json(self):
        return json.dumps({"architecture": self.architecture, "input_shape": [1, 8, 8],
                           "classes": list(range(10)), "normalization": "pixel / 16", "version": 1}, sort_keys=True)

    @classmethod
    def load(cls, payload):
        from safetensors import SafetensorError
        if not isinstance(payload, bytes) or len(payload) > 1_000_000:
            raise ValueError("CNN checkpoint must be bounded safetensors bytes")
        torch, load, _ = runtime()
        try:
            header_size = int.from_bytes(payload[:8], "little")
            if not 2 <= header_size <= 100_000:
                raise ValueError("Invalid safetensors header")
            header = json.loads(payload[8:8 + header_size])
            metadata = json.loads(header.get("__metadata__", {}).get("taskmint", "{}"))
            if metadata.get("architecture") != cls.architecture:
                raise ValueError("Unsupported CNN architecture")
            state = load(payload)
            adapter = cls()
            expected = adapter.model.state_dict()
            if set(state) != set(expected) or any(state[k].shape != expected[k].shape or state[k].dtype != expected[k].dtype or not torch.isfinite(state[k]).all() for k in state):
                raise ValueError("Invalid CNN tensors")
            adapter.model.load_state_dict(state, strict=True)
            return adapter
        except (KeyError, TypeError, json.JSONDecodeError, RuntimeError, SafetensorError) as exc:
            raise ValueError("Invalid CNN checkpoint") from exc

    def inspect(self):
        return {"architecture": self.architecture, "task": "classification", "device": "cpu",
                "input_shape": [1, 8, 8], "classes": 10,
                "parameters": sum(p.numel() for p in self.model.parameters()),
                "supported_interventions": ["fine_tune", "adam_learning_rate"]}

    def predict(self, x):
        torch, _, _ = runtime()
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 4 or tuple(x.shape[1:]) != (1, 8, 8) or not np.isfinite(x).all() or len(x) > 20_000:
            raise ValueError("Expected finite N×1×8×8 normalized images")
        self.model.eval()
        with torch.no_grad():
            return torch.softmax(self.model(torch.from_numpy(x)), dim=1).numpy()

    def evaluate(self, x, y):
        return metrics(y, self.predict(x))

    def diagnose(self, x, y):
        return {"overall_state": "Insufficient evidence", "metrics": self.evaluate(x, y),
                "reason": "Predictive errors alone do not identify a training or architecture fault."}

    def propose_interventions(self):
        return [{"id": "fine_tune", "optimizer": "Adam", "learning_rate": .003,
                 "risk": "bounded_same_architecture_copy"}]

    def train(self, x, y, epochs=1, learning_rate=.003, budget=None, seed=0, emit=lambda e: None):
        torch, _, _ = runtime()
        budget = budget or Budget(30)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        generator = torch.Generator().manual_seed(seed)
        tx, ty = torch.from_numpy(x.astype(np.float32)), torch.from_numpy(y.astype(np.int64))
        completed = 0
        for epoch in range(min(max(int(epochs), 0), 40)):
            self.model.train()
            for batch in torch.randperm(len(y), generator=generator).split(64):
                if not budget.available():
                    return completed
                optimizer.zero_grad()
                loss = torch.nn.functional.cross_entropy(self.model(tx[batch]), ty[batch])
                loss.backward()
                optimizer.step()
                budget.steps += 1
            completed += 1
            emit({"stage": "train", "epoch": completed, "training_steps": budget.steps})
        return completed

    def save(self):
        _, _, save = runtime()
        return save({k: v.detach().cpu().contiguous() for k, v in self.model.state_dict().items()},
                    metadata={"taskmint": self.manifest_json()})

    def verify(self, y, before, after, max_regression=.02):
        return paired_gate(y, before, after, max_regression)


def run_experiment(config, emit=lambda e: None):
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split
    seed = int(config.get("seed", 17))
    epochs = min(max(int(config.get("epochs", 12)), 1), 40)
    budget = Budget(config.get("seconds", 30))
    emit({"stage": "load", "domain": "vision", "message": "Loading sklearn Digits (1797 real images)."})
    dataset = load_digits()
    x, y = dataset.images.astype(np.float32)[:, None] / 16, dataset.target.astype(np.int64)
    all_rows = np.arange(len(y))
    selection, test = train_test_split(all_rows, test_size=.2, stratify=y, random_state=seed)
    train, validation = train_test_split(selection, test_size=.25, stratify=y[selection], random_state=seed + 1)
    original = VisionAdapter(seed)
    # A deliberately short initial training state is explicit; this scenario
    # tests continued adaptation, not repair of an already optimized CNN.
    original.train(x[train], y[train], epochs=2, budget=budget, seed=seed, emit=emit)
    original_bytes = original.save()
    candidate = copy.deepcopy(original)
    initial_validation = original.evaluate(x[validation], y[validation])
    candidate.train(x[train], y[train], epochs=epochs, budget=budget, seed=seed + 2, emit=emit)
    candidate_validation = candidate.evaluate(x[validation], y[validation])
    validation_selected = candidate_validation["log_loss"] < initial_validation["log_loss"]
    candidate_bytes = candidate.save()
    # Freeze both artifacts before revealing held-out labels to the proof gate.
    emit({"stage": "verify", "message": "Candidate frozen; single independent held-out comparison."})
    before, after = original.predict(x[test]), candidate.predict(x[test])
    proof = paired_gate(y[test], before, after, float(config.get("max_regression", .02)))
    proof["accepted"] = bool(proof["accepted"] and validation_selected)
    proof["validation_selected"] = validation_selected
    selected = "candidate" if proof["accepted"] else "original"
    emit({"stage": "complete", "selected_role": selected, "accepted": proof["accepted"]})
    return {"domain": "vision", "status": "completed", "selected_role": selected,
            "adapter": original.inspect(), "config": dict(config), "proof": proof,
            "baseline": metrics(y[test], before), "candidate": metrics(y[test], after),
            "validation": {"baseline": initial_validation, "candidate": candidate_validation},
            "diagnosis": original.diagnose(x[validation], y[validation]), "costs": budget.costs(),
            "manifest": {"dataset": "sklearn.datasets.load_digits", "source": "https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html",
                         "data_hash": digest(x), "seed": seed,
                         "split_hashes": {"train": digest(train), "validation": digest(validation), "test": digest(test)},
                         "split_rows": {"train": len(train), "validation": len(validation), "test": len(test)},
                         "test_access_count": 1, "original_hash": digest(original_bytes), "candidate_hash": digest(candidate_bytes),
                         "initialization": "seeded CNN trained two epochs, then bounded continuation",
                         "device": "cpu", "cuda_tested": False},
            "artifact_blobs": [{"role": role, "filename": f"digits-{role}.safetensors", "format": "safetensors", "payload": payload}
                               for role, payload in [("original", original_bytes), ("candidate", candidate_bytes)]]}
