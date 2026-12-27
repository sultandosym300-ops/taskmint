"""Real small CPU learners; validation selection is frozen before one final test."""
import time

import numpy as np
from scipy.stats import t
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from .data import digest


def predict(state, X):
    X = np.asarray(X, float)
    if state['kind'] == 'constant':
        return np.tile(state['value'], (len(X), 1)) if state['task'] == 'classification' else np.full(len(X), state['value'])
    if state['kind'] == 'persistence':
        return X[:, -1]
    transformed = (X - np.asarray(state['mean'])) / np.asarray(state['scale'])
    scores = transformed @ np.asarray(state['coef']).T + np.asarray(state['intercept'])
    if state['task'] == 'regression':
        return scores.reshape(-1)
    if scores.shape[1] == 1:
        p = 1 / (1 + np.exp(-np.clip(scores[:, 0], -700, 700)))
        return np.column_stack([1 - p, p])
    scores -= scores.max(axis=1, keepdims=True)
    exp = np.exp(scores)
    return exp / exp.sum(axis=1, keepdims=True)


def loss(task, y, pred):
    if task == 'classification':
        return -np.log(np.clip(pred[np.arange(len(y)), y.astype(int)], 1e-12, 1))
    return np.abs(y - pred)


def metrics(task, y, pred):
    return {'log_loss': float(loss(task, y, pred).mean()), 'accuracy': float(np.mean(pred.argmax(1) == y))} if task == 'classification' else {'mae': float(np.abs(y-pred).mean()), 'rmse': float(np.sqrt(np.mean((y-pred)**2)))}


def train(plan, data, config, emit):
    started, cpu = time.perf_counter(), time.process_time()
    X, y, splits, task = data['X'], data['y'], data['splits'], plan['task']
    tr, va, te = (splits[key] for key in ('train', 'validation', 'test'))
    classes = data['manifest']['classes']
    if task == 'classification':
        base = {'kind': 'constant', 'value': (np.bincount(y[tr].astype(int), minlength=len(classes)) / len(tr)).tolist(), 'task': task, 'classes': classes}
    else:
        base = {'kind': 'persistence', 'task': task} if plan['adapter'] == 'timeseries' else {'kind': 'constant', 'value': float(y[tr].mean()), 'task': task}
    base.update({'audio':plan['adapter']=='audio','feature_names':data['manifest']['features']})
    scaler = StandardScaler().fit(X[tr])
    checkpoint = config.get('resume_checkpoint')
    trials, states = [], []
    if checkpoint:
        if checkpoint.get('fingerprint') != data['manifest']['fingerprint'] or checkpoint.get('plan_key') != digest([plan['adapter'], plan['seed']]):
            raise ValueError('Checkpoint does not match dataset and deterministic plan')
        trials, states = list(checkpoint['trials']), list(checkpoint['states'])
        if not len(trials) == len(states) <= 3:
            raise ValueError('Invalid checkpoint')
    for number, parameter in enumerate((.1, 1., 10.)):
        if number < len(states):
            continue
        if time.perf_counter()-started > plan['seconds'] or time.process_time()-cpu > plan['seconds']:
            break
        emit({'type': 'candidate_started', 'candidate': number, 'parameter': parameter})
        model = LogisticRegression(C=parameter, max_iter=400, random_state=plan['seed']) if task == 'classification' else Ridge(alpha=parameter)
        model.fit(scaler.transform(X[tr]), y[tr])
        state = {'kind': 'linear', 'task': task, 'mean': scaler.mean_.tolist(), 'scale': scaler.scale_.tolist(),
                 'coef': np.atleast_2d(model.coef_).tolist(), 'intercept': np.atleast_1d(model.intercept_).tolist(),
                 'classes': classes, 'feature_names': data['manifest']['features'], 'audio': plan['adapter'] == 'audio'}
        validation = float(loss(task, y[va], predict(state, X[va])).mean())
        trials.append({'candidate': number, 'parameter': parameter, 'validation_loss': validation, 'training_rows': len(tr), 'selection_data': 'validation_only'})
        states.append(state)
        emit({'type': 'checkpoint', 'checkpoint': {'fingerprint': data['manifest']['fingerprint'], 'plan_key': digest([plan['adapter'], plan['seed']]), 'trials': trials.copy(), 'states': states.copy()}, 'candidate': number, 'validation_loss': validation})
    if not states:
        raise TimeoutError('CPU budget expired before a candidate finished')
    winner = int(np.argmin([trial['validation_loss'] for trial in trials]))
    selected = states[winner]
    emit({'type': 'selection_frozen', 'candidate': winner, 'uses_test_for_selection': False})
    before, after = predict(base, X[te]), predict(selected, X[te])
    delta = loss(task, y[te], before)-loss(task, y[te], after)
    mean = float(delta.mean())
    radius = float(t.ppf(.975, len(te)-1)*delta.std(ddof=1)/np.sqrt(len(te)))
    interval = [mean-radius, mean+radius]
    groups = []
    if task == 'classification':
        for label in np.unique(y[te]):
            mask = y[te] == label
            regression = float(-delta[mask].mean())
            groups.append({'class':classes[int(label)],'rows':int(mask.sum()),'loss_regression':regression,'regression':bool(regression>.02),'status':'observed_slice_guard_not_causal_evidence'})
    proof = {'accepted': bool(interval[0] > 0 and not any(group['regression'] for group in groups)), 'metric': plan['metric'], 'baseline': float(loss(task,y[te],before).mean()),
             'candidate': float(loss(task,y[te],after).mean()), 'gain': mean, 'interval': interval,
             'protocol': 'validation_selection_frozen_before_one_test', 'confidence': .95, 'groups':groups,
             'limitations': 'Paired t interval is conditional on one dataset and split; temporal correlation makes time-series intervals descriptive, not formal evidence.'}
    if plan['adapter'] == 'timeseries':
        proof['accepted'] = False
        proof['status'] = 'dependent_temporal_holdout_no_independent_promotion_claim'
    errors = loss(task, y[va], predict(selected, X[va]))
    worst = np.argsort(errors)[-min(5, len(errors)):]
    report = {'proof': proof, 'metrics': {'baseline': metrics(task,y[te],before), 'candidate': metrics(task,y[te],after)},
              'selection': {'candidate': winner, 'uses_test_for_selection': False, 'criterion': 'lowest_validation_loss', 'trials': trials},
              'architecture': {'baseline': base['kind'], 'candidate': 'standardized_logistic_regression' if task == 'classification' else 'standardized_ridge', 'parameters': int(np.asarray(selected['coef']).size+np.asarray(selected['intercept']).size)},
              'data_needs': {'status': 'observed_errors_not_causal_diagnosis', 'worst_validation_rows': [int(va[i]) for i in worst], 'action': 'Collect independently labeled examples near these errors; no labels were invented'},
              'costs': {'wall_seconds': time.perf_counter()-started, 'cpu_seconds': time.process_time()-cpu, 'budget_seconds': plan['seconds'], 'candidates_completed': len(trials), 'granularity': 'cooperative_per_fit_with_supervisor_hard_timeout'},
              'resume': {'granularity': 'completed_candidate_checkpoint', 'restored_candidates': len(checkpoint['states']) if checkpoint else 0}}
    return report, base, selected
