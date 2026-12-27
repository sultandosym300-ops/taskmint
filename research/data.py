"""Versioned real datasets and train-only preprocessing with duplicate-safe splits."""
from dataclasses import dataclass
import hashlib

import numpy as np
import sklearn
from sklearn.datasets import load_breast_cancer, load_diabetes, load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATASETS = {
    "diabetes": ("regression", "https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset"),
    "breast_cancer": ("classification", "https://scikit-learn.org/stable/datasets/toy_dataset.html#breast-cancer-dataset"),
    "wine": ("classification", "https://scikit-learn.org/stable/datasets/toy_dataset.html#wine-recognition-dataset"),
}


def verify_partition_indices(partitions, row_count):
    """Fail closed if a generated research split overlaps, omits or repeats rows."""
    if not isinstance(row_count, int) or row_count < 1 or not isinstance(partitions, dict):
        raise ValueError("Invalid research partition manifest")
    seen = set()
    verified = {}
    for name in ("train", "calibration", "validation", "test"):
        values = partitions.get(name)
        if values is None:
            raise ValueError(f"Research partition is missing: {name}")
        indices = np.asarray(values)
        if indices.ndim != 1 or indices.dtype.kind not in "iu" or len(indices) == 0:
            raise ValueError(f"Research partition is empty or malformed: {name}")
        current = set(int(i) for i in indices)
        if len(current) != len(indices) or min(current) < 0 or max(current) >= row_count:
            raise ValueError(f"Research partition contains duplicate or out-of-range rows: {name}")
        if seen.intersection(current):
            raise ValueError("Research partitions overlap")
        seen.update(current)
        verified[name] = indices.astype(np.int64, copy=False)
    if len(seen) != row_count:
        raise ValueError("Research partitions do not cover every source row exactly once")
    return verified


@dataclass(frozen=True)
class SelectionData:
    x: np.ndarray
    y: np.ndarray
    calibration_x: np.ndarray
    calibration_y: np.ndarray
    validation_x: np.ndarray
    validation_y: np.ndarray
    task: str
    classes: int
    fingerprint: str
    features: tuple[str, ...]
    target_mean: float
    target_scale: float
    dataset: str


@dataclass(frozen=True)
class TaskData:
    selection: SelectionData
    test_x: np.ndarray
    test_y: np.ndarray
    manifest: dict


def load_task(name, seed):
    if name not in DATASETS:
        raise ValueError("Unsupported benchmark dataset")
    raw = {"diabetes": lambda: load_diabetes(scaled=False), "breast_cancer": load_breast_cancer,
           "wine": load_wine}[name]()
    x, y = np.asarray(raw.data, dtype=np.float64), np.asarray(raw.target)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Dataset contains missing or nonfinite values")
    task = DATASETS[name][0]
    # A feature vector is a split group, even when duplicated with another label.
    _, first, inverse, counts = np.unique(x, axis=0, return_index=True, return_inverse=True, return_counts=True)
    unique = np.arange(len(first))
    labels = y[first]
    conflict = sum(len(np.unique(y[inverse == i])) > 1 for i in range(len(first)))
    stratify = labels if task == "classification" else None
    train_groups, test_groups = train_test_split(unique, test_size=.2, random_state=seed, stratify=stratify)
    fit_groups, val_groups = train_test_split(train_groups, test_size=.25, random_state=seed + 1,
                                             stratify=labels[train_groups] if stratify is not None else None)
    fit_groups, calibration_groups = train_test_split(fit_groups, test_size=.15, random_state=seed + 2,
                                                     stratify=labels[fit_groups] if stratify is not None else None)
    indices = verify_partition_indices({
        "train": np.flatnonzero(np.isin(inverse, fit_groups)),
        "calibration": np.flatnonzero(np.isin(inverse, calibration_groups)),
        "validation": np.flatnonzero(np.isin(inverse, val_groups)),
        "test": np.flatnonzero(np.isin(inverse, test_groups)),
    }, len(x))
    # Also verify that exact duplicate feature groups never straddle partitions.
    group_partition = {}
    for partition_name, rows in indices.items():
        for group in np.unique(inverse[rows]):
            prior = group_partition.setdefault(int(group), partition_name)
            if prior != partition_name:
                raise ValueError("Duplicate feature groups cross research partitions")
    train, calibration, validation, test = (indices[name] for name in
                                            ("train", "calibration", "validation", "test"))
    scaler = StandardScaler().fit(x[train])
    transformed = scaler.transform(x)
    mean = float(y[train].mean()) if task == "regression" else 0.
    scale = max(float(y[train].std()), 1e-8) if task == "regression" else 1.
    fingerprint = hashlib.sha256(x.astype("<f8").tobytes() + y.astype("<f8").tobytes()).hexdigest()
    manifest = {"name": name, "source": DATASETS[name][1], "sklearn_version": sklearn.__version__,
                "sha256": fingerprint, "synthetic": False, "seed": seed, "rows": len(x),
                "features": len(raw.feature_names), "duplicate_rows": int(np.sum(counts - 1)),
                "conflicting_duplicate_groups": conflict, "missing_values": 0,
                "group_policy": "Exact feature duplicates kept together; no subject/site IDs supplied by these loaders.",
                "preprocessing": {"fit_partition": "train", "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
                                  "target_mean": mean, "target_scale": scale},
                "partition_rows": {key: len(value) for key, value in indices.items()},
                "partition_index_sha256": {key: hashlib.sha256(value.astype("<i8").tobytes()).hexdigest()
                                            for key, value in indices.items()},
                **{key: value.tolist() for key, value in indices.items()}}
    selection = SelectionData(transformed[train], y[train], transformed[calibration], y[calibration],
                              transformed[validation], y[validation], task,
                              len(np.unique(y)) if task == "classification" else 0, fingerprint,
                              tuple(str(n) for n in raw.feature_names), mean, scale, name)
    return TaskData(selection, transformed[test], y[test].copy(), manifest)
