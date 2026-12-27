"""Data-only model packages; uploaded preprocessing is never silently refitted."""
import hashlib
import json
from types import SimpleNamespace

import numpy as np

from adapters.tabular import Model, NAME, read_dataset
from repair3.adapters import build, from_checkpoint
from repair3.data import Observed
from research.data import SelectionData


def load_package(payload):
    if not isinstance(payload, dict):
        raise ValueError('Provide a supported numeric JSON model')
    if payload.get('version') == 'taskmint.mlp/1':
        legacy = Model.model_validate(payload)
        if len(legacy.layers) > 2:
            raise ValueError('Autonomous legacy adapter supports linear or one-hidden-layer MLP; original Studio supports deeper imports')
        family = 'mlp' if len(legacy.layers) == 2 else 'linear'
        model = build(family, legacy.task, len(legacy.features), 2 if legacy.task == 'classification' else 0,
                      len(legacy.layers[0].bias) if family == 'mlp' else 1, 42, legacy.target_mean, legacy.target_scale)
        x = np.zeros((4, len(legacy.features)))
        y = np.array([0., 1., 0., 1.]) if legacy.task == 'classification' else np.zeros(4)
        model.fit_epoch(x, y)
        if family == 'mlp':
            model.model.coefs_ = [np.array(layer.weights) for layer in legacy.layers]
            model.model.intercepts_ = [np.array(layer.bias) for layer in legacy.layers]
        else:
            weights = np.array(legacy.layers[0].weights).T
            model.model.coef_ = weights if legacy.task == 'classification' else weights[0]
            model.model.intercept_ = np.array(legacy.layers[0].bias)
        meta = {'features': legacy.features, 'mean': legacy.mean, 'scale': legacy.scale}
        return model, meta
    if set(payload) != {'format', 'features', 'mean', 'scale', 'adapter'} or payload.get('format') != 'taskmint.autonomy-model/1':
        raise ValueError('Supported formats: taskmint.mlp/1 and taskmint.autonomy-model/1; pickle/code are forbidden')
    model = from_checkpoint(payload['adapter'])
    features = payload['features']
    if (not isinstance(features, list) or len(features) != model.input_features or len(set(features)) != len(features)
            or any(not isinstance(f, str) or not NAME.fullmatch(f) or f in ('target', 'group') for f in features)):
        raise ValueError('Invalid feature schema')
    mean, scale = np.asarray(payload['mean'], float), np.asarray(payload['scale'], float)
    if (mean.shape != (len(features),) or scale.shape != mean.shape or not np.isfinite(mean).all()
            or not np.isfinite(scale).all() or np.abs(mean).max() > 1e10 or np.any(scale < 1e-8) or np.any(scale > 1e10)):
        raise ValueError('Invalid uploaded preprocessing')
    return model, {'features': features, 'mean': mean.tolist(), 'scale': scale.tolist()}


def package_for(adapter, meta):
    return {'format': 'taskmint.autonomy-model/1', **meta, 'adapter': adapter.checkpoint()}


def parse_dataset(raw, adapter, meta):
    # Reuse bounded numeric parser; class vocabulary is validated explicitly below.
    data = read_dataset(raw, SimpleNamespace(features=meta['features'], task='regression'))
    if adapter.task == 'classification':
        if not np.isin(data.y, np.arange(adapter.classes)).all():
            raise ValueError('Targets must be registered integer classes')
        if any(len(np.unique(data.y[i])) < 2 for i in data.split()):
            raise ValueError('Every split must contain at least two classes')
    return data


def prepare(payload, raw, seed, include_memory=False):
    model, meta = load_package(payload)
    data = parse_dataset(raw, model, meta)
    fit, validation, test = data.split()
    # Calibration groups are disjoint from fitting and selected using only feature keys.
    buckets = {i:hashlib.sha256(b'autonomy-control-v2:' + data.keys[i]).digest()[0] for i in fit}
    memory = np.array([i for i in fit if buckets[i] < 64], int)
    calibration = np.array([i for i in fit if 64 <= buckets[i] < 112], int)
    train = np.array([i for i in fit if buckets[i] >= 112], int)
    if min(len(train), len(calibration)) < 12:
        raise ValueError('Need at least 12 independent calibration and training rows; provide more varied examples')
    x = (data.x - meta['mean']) / meta['scale']
    if not np.isfinite(x).all() or np.abs(x).max() > 1e8:
        raise ValueError('Uploaded preprocessing produces unsafe numeric values')
    selection = SelectionData(x[train], data.y[train], x[calibration], data.y[calibration],
                              x[validation], data.y[validation], model.task, model.classes, data.fingerprint,
                              tuple(meta['features']), model.target_mean, model.target_scale, 'owner_upload')
    source_id = hashlib.sha256(b'autonomy-source-v2:' + b''.join(sorted(set(data.keys)))).hexdigest()
    observed = Observed(selection, source_id, 'Uploaded model', {'provenance': 'owner_upload_unverified_training_history',
                        'feature_keys':[hashlib.sha256(key).hexdigest() for key in sorted(set(data.keys))]})
    manifest = {'seed': seed, 'fingerprint': data.fingerprint, 'rows': len(data.x),
                'source_id':source_id,'train': train.tolist(), 'calibration': calibration.tolist(), 'validation': validation.tolist(), 'memory':memory.tolist(), 'test': test.tolist(),
                'split_policy': 'Fixed feature-hash groups; row order, labels, requested seed do not change test membership',
                'preprocessing': {'source': 'uploaded_model_unchanged', **meta},
                'test_independence': 'Conditional: owner must confirm these examples were not used in original model training',
                'holdout_keys': data.holdout_keys}
    result = (model, meta, observed, {'x': x[test], 'y': data.y[test], 'groups': data.groups[test]}, manifest)
    bank = {'x':x[memory],'y':data.y[memory],'groups':data.groups[memory],
            'keys':[hashlib.sha256(data.keys[i]).hexdigest() for i in memory]}
    return (*result,bank) if include_memory else result
