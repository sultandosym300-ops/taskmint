"""Bounded, data-only neural network and CSV adapter."""
import csv
import hashlib
import io
import re
from dataclasses import dataclass
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy.special import expit
from sklearn.preprocessing import StandardScaler

MAX_ROWS = 20_000
NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,39}\Z")


class Layer(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    weights: list[list[float]] = Field(min_length=1, max_length=64)
    bias: list[float] = Field(min_length=1, max_length=64)


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    version: Literal["taskmint.mlp/1"]
    task: Literal["regression", "classification"]
    features: list[str] = Field(min_length=1, max_length=24)
    mean: list[float]
    scale: list[float]
    target_mean: float = 0.
    target_scale: float = Field(default=1., ge=1e-8, le=1e10)
    layers: list[Layer] = Field(min_length=1, max_length=3)

    @model_validator(mode="after")
    def shape(self):
        width = len(self.features)
        if len(set(self.features)) != width or any(
            not NAME.fullmatch(name) or name in {"target", "group"} for name in self.features
        ):
            raise ValueError("Feature names must be unique identifiers and exclude target and group")
        if len(self.mean) != width or len(self.scale) != width:
            raise ValueError("Feature normalization must match input width")
        if any(abs(x) > 1e10 for x in self.mean) or any(not 1e-8 <= x <= 1e10 for x in self.scale):
            raise ValueError("Normalization is out of range")
        if abs(self.target_mean) > 1e10:
            raise ValueError("Target offset is out of range")
        for layer in self.layers:
            if len(layer.weights) != width or any(len(row) != len(layer.bias) for row in layer.weights):
                raise ValueError("Incompatible layer dimensions")
            if any(abs(x) > 1e6 for row in layer.weights for x in row) or any(abs(x) > 1e6 for x in layer.bias):
                raise ValueError("Layer parameters are out of range")
            width = len(layer.bias)
        if width != 1 or (self.task == "classification" and (self.target_mean != 0 or self.target_scale != 1)):
            raise ValueError("Expected one scalar output with an optional regression transform")
        return self

    def predict(self, values: np.ndarray) -> np.ndarray:
        activation = (values - self.mean) / self.scale
        for index, layer in enumerate(self.layers):
            activation = activation @ np.asarray(layer.weights) + layer.bias
            if index < len(self.layers) - 1:
                activation = np.maximum(activation, 0)
        output = activation[:, 0]
        return expit(output) if self.task == "classification" else output * self.target_scale + self.target_mean


@dataclass(frozen=True)
class Partition:
    x: np.ndarray
    y: np.ndarray
    groups: np.ndarray
    keys: list[bytes]


@dataclass(frozen=True)
class Data:
    features: list[str]
    x: np.ndarray
    y: np.ndarray
    groups: np.ndarray
    keys: list[bytes]

    def partition(self, indices):
        return Partition(self.x[indices], self.y[indices], self.groups[indices],
                         [self.keys[i] for i in indices])

    def split(self):
        # Fixed partition for a feature vector regardless of row order, labels or group.
        partitions = [[], [], []]
        for index, key in enumerate(self.keys):
            bucket = int.from_bytes(hashlib.sha256(b"taskmint-split-v1:" + key).digest()[:8], "big") % 100
            partitions[0 if bucket < 60 else 1 if bucket < 80 else 2].append(index)
        if min(map(len, partitions)) < 15:
            raise ValueError("Each partition needs at least 15 rows with a sufficiently varied feature set")
        return tuple(np.asarray(part, dtype=int) for part in partitions)

    @property
    def fingerprint(self):
        # Order-independent identity including labels and groups. Raw-byte hashes are
        # also persisted by the API for file-level provenance.
        rows = sorted(
            key + np.float64(y).astype("<f8").tobytes() + str(group).encode("utf-8")
            for key, y, group in zip(self.keys, self.y, self.groups)
        )
        return hashlib.sha256(b"".join(hashlib.sha256(row).digest() for row in rows)).hexdigest()

    @property
    def holdout_keys(self):
        test = self.split()[2]
        return sorted({hashlib.sha256(self.keys[i]).hexdigest() for i in test})

    def profile(self):
        train, val, test = self.split()
        values = self.x[train]
        groups, counts = np.unique(self.groups[train], return_counts=True)
        return {"rows": len(self.x), "train": len(train), "validation": len(val), "test": len(test),
                "features": [{"name": name, "mean": float(column.mean()), "std": float(column.std()),
                              "min": float(column.min()), "max": float(column.max())}
                             for name, column in zip(self.features, values.T)],
                "groups": [{"group": str(name), "rows": int(count)} for name, count in zip(groups, counts)]}


def read_dataset(raw: bytes, model: Model) -> Data:
    try:
        reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
        header = next(reader, [])
        required = {*model.features, "target"}
        if len(set(header)) != len(header) or set(header) not in (required, required | {"group"}):
            raise ValueError("CSV header must match the model features, target, and optional group")
        features = [header.index(name) for name in model.features]
        target = header.index("target")
        group = header.index("group") if "group" in header else None
        x, y, groups = [], [], []
        for row_number, row in enumerate(reader, 2):
            if len(x) >= MAX_ROWS or len(row) != len(header):
                raise ValueError(f"Invalid column count or exceeded {MAX_ROWS} rows at CSV row {row_number}")
            try:
                x.append([float(row[index]) for index in features])
                y.append(float(row[target]))
            except ValueError as exc:
                raise ValueError(f"Expected numeric features and target at row {row_number}") from exc
            label = row[group].strip() if group is not None else "all"
            if not label or len(label) > 48 or any(ord(c) < 32 for c in label):
                raise ValueError(f"Invalid group at row {row_number}")
            groups.append(label)
    except (UnicodeDecodeError, csv.Error) as exc:
        raise ValueError("Invalid UTF-8 CSV") from exc
    values, targets = np.asarray(x, dtype="<f8"), np.asarray(y, dtype="<f8")
    if len(values) < 80 or len(set(groups)) > 32:
        raise ValueError("Provide 80–20,000 rows and no more than 32 groups")
    if not np.isfinite(values).all() or not np.isfinite(targets).all():
        raise ValueError("All numeric values must be finite")
    if np.abs(values).max() > 1e8 or np.abs(targets).max() > 1e8:
        raise ValueError("Numeric magnitudes must stay within 100 million")
    if model.task == "classification" and not set(targets).issubset({0., 1.}):
        raise ValueError("Binary targets must be 0 or 1")
    values[values == 0] = 0
    canonical = np.argsort(model.features)
    keys = [row[canonical].tobytes() for row in values]
    data = Data(model.features, values, targets, np.asarray(groups), keys)
    partitions = data.split()
    if model.task == "classification" and any(len(set(targets[part])) != 2 for part in partitions):
        raise ValueError("Both binary classes must appear in every partition")
    return data


def prepare(x):
    scaler = StandardScaler().fit(x)
    return scaler.mean_, np.maximum(scaler.scale_, 1e-8)
