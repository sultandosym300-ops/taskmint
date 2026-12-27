"""Observed selection inputs are structurally separated from injected-defect truth."""
from dataclasses import dataclass
import hashlib

import numpy as np
from scipy.special import expit
from sklearn.preprocessing import StandardScaler

from research.data import SelectionData, load_task


@dataclass(frozen=True)
class Observed:
    data: SelectionData
    source_id: str
    name: str
    metadata: dict


@dataclass(frozen=True)
class Case:
    observed: Observed
    test_x: np.ndarray
    test_y: np.ndarray
    truth: dict
    manifest: dict
    initial_spec: dict


def opaque(value):
    return hashlib.sha256(value.encode()).hexdigest()


def natural_case(name, seed):
    task = load_task(name, seed)
    return Case(Observed(task.selection, "natural:" + name, name, {"known_groups": False,
                "preprocessing_audit": {"consistent": True}, "unavailable_at_inference": []}),
                task.test_x, task.test_y, {"issue": None, "status": "natural_unknown_cause"}, task.manifest,
                {"hidden": None, "epochs": 6, "lr": .003})


def make_case(issue, task, seed, role="target", source_variant=0):
    """Defect recipe affects data/model construction but never enters Observed."""
    source = f"controlled:{role}:{task}:{source_variant}"
    offset = int(opaque(source)[:7], 16)
    rng = np.random.default_rng(seed + offset)
    n, width = (180, 20) if issue == "overfitting" else (320, 8)
    x = rng.normal(size=(n, width))
    signal = 2.5 * x[:, 0] + 1.5 * np.sin(x[:, 1]) - x[:, 2] * x[:, 3]
    if issue == "underfitting":
        signal = 3 * x[:, 0] * x[:, 1] + 2 * (x[:, 2] ** 2 - 1)
    if issue == "missing_features":
        signal = .3 * x[:, 0] + 4 * rng.normal(size=n)  # unavailable measurement never exposed as a repair feature
    y = signal + rng.normal(0, .3, n) if task == "regression" else (rng.random(n) < expit(signal)).astype(int)
    order = rng.permutation(n)
    train, calibration, validation, test = np.split(order, [int(n*.5), int(n*.6), int(n*.8)])
    if task == "classification":
        # Guarantee both classes in each finite fold without using test for selection.
        from sklearn.model_selection import train_test_split
        left, test = train_test_split(np.arange(n), test_size=.2, stratify=y, random_state=seed)
        left, validation = train_test_split(left, test_size=.25, stratify=y[left], random_state=seed+1)
        train, calibration = train_test_split(left, test_size=1/6, stratify=y[left], random_state=seed+2)
    clean_y = y.copy()
    corrupted = np.array([], dtype=int)
    if issue == "label_noise":
        corrupted = rng.choice(train, max(1, len(train)//10), replace=False)
        y[corrupted] = 1-y[corrupted] if task == "classification" else y[corrupted] + 6 * np.std(y[train])
    if issue == "class_imbalance":
        minority = train[y[train] == 1]
        keep = rng.choice(minority, max(3, len(minority)//10), replace=False)
        train = np.sort(np.r_[train[y[train] == 0], keep])
    if issue == "distribution_shift":
        x[train, 0] -= 1.5
        x[validation, 0] += 1.5
        x[test, 0] += 1.5
        # Known construction is covariate shift: labels still follow the same function.
        for indices in (train, calibration, validation, test):
            signal_part = 2.5*x[indices,0] + 1.5*np.sin(x[indices,1]) - x[indices,2]*x[indices,3]
            y[indices] = (signal_part + rng.normal(0,.3,len(indices)) if task == "regression"
                          else (rng.random(len(indices)) < expit(signal_part)).astype(int))
    if issue == "overfitting":
        train = train[:max(35,len(train)//2)]
    unavailable = []
    if issue == "data_leakage":
        unavailable = [x.shape[1]]
        leak = y.astype(float).copy()
        leak[np.r_[calibration,validation,test]] = 0  # unavailable on every nontraining partition
        x = np.column_stack([x, leak])
    scaler = StandardScaler().fit(x[train])
    transformed = scaler.transform(x)
    audit = {"consistent": True}
    if issue == "preprocessing":
        transformed[train, 0] *= 20
        audit = {"consistent": False, "train_extra_scale": [20.] + [1.] * (x.shape[1]-1)}
    mean = float(y[train].mean()) if task == "regression" else 0.
    scale = max(float(y[train].std()),1e-8) if task == "regression" else 1.
    sha = hashlib.sha256(x.astype("<f8").tobytes()+y.astype("<f8").tobytes()).hexdigest()
    features = tuple(f"x{i}" for i in range(x.shape[1]))
    data = SelectionData(transformed[train],y[train],transformed[calibration],y[calibration],
                         transformed[validation],y[validation],task,2 if task == "classification" else 0,
                         sha,features,mean,scale,"controlled:"+opaque(source)[:16])
    observed = Observed(data,source,"controlled:"+opaque(source+str(seed)+issue)[:12],
                        {"known_groups": False,"preprocessing_audit":audit,"unavailable_at_inference":unavailable})
    manifest = {"name":observed.name,"recipe_version":"taskmint.controlled-failures/1","source_id":source,"sha256":sha,"synthetic":True,"seed":seed,
                "rows":n,"features":len(features),"duplicate_rows":int(len(x)-len(np.unique(x,axis=0))),
                "missing_values":int(np.count_nonzero(~np.isfinite(x))),
                "preprocessing":{"mean":scaler.mean_.tolist(),"scale":scaler.scale_.tolist(),"target_mean":mean,"target_scale":scale},
                **{name:indices.tolist() for name,indices in zip(("train","calibration","validation","test"),(train,calibration,validation,test))}}
    truth = {"issue":issue,"task":task,"injected_fraction":len(corrupted)/max(len(train),1),
             "corrupted_training_positions":np.flatnonzero(np.isin(train,corrupted)).tolist(),
             "shift_subtype":"covariate" if issue == "distribution_shift" else None,
             "truth_scope":"Known intervention recipe; does not guarantee it is the sole realized failure cause.",
             "hidden_information_recoverable":False if issue == "missing_features" else None}
    initial = {"hidden":2 if issue == "underfitting" else 64 if issue == "overfitting" else None,
               "epochs":24 if issue == "overfitting" else 6,"lr":1e-6 if issue == "optimization" else .003,
               "temperature":.2 if issue == "poor_calibration" else 1.}
    return Case(observed,transformed[test],y[test].copy(),truth,manifest,initial)
