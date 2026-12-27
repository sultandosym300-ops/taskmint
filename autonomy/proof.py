"""One frozen comparison. Bootstrap resamples feature-vector clusters, never rows independently."""
import numpy as np
from research.evaluation import individual_loss


def verify(y, before, after, x, groups, metric, seed, max_regression):
    a, b = individual_loss(y, before, metric), individual_loss(y, after, metric)
    _, inverse = np.unique(x, axis=0, return_inverse=True)
    clusters = len(np.unique(inverse))
    counts = np.bincount(inverse)
    left, right = np.bincount(inverse, weights=a), np.bincount(inverse, weights=b)
    rng = np.random.default_rng(seed + 910)
    draws = rng.integers(0, clusters, (1000, clusters))
    den = counts[draws].sum(axis=1)
    aa, bb = left[draws].sum(axis=1)/den, right[draws].sum(axis=1)/den
    if metric == 'rmse':
        aa, bb = np.sqrt(aa), np.sqrt(bb)
    interval = np.quantile(aa-bb, [.025, .975]).tolist()
    def aggregate(values):
        return float(np.sqrt(values.mean()) if metric == 'rmse' else values.mean())
    slices = []
    for label in np.unique(groups):
        mask = groups == label
        baseline, candidate = aggregate(a[mask]), aggregate(b[mask])
        count = len(np.unique(inverse[mask]))
        slices.append({'group':str(label), 'rows':int(mask.sum()), 'clusters':count,
                       'baseline':baseline, 'candidate':candidate,
                       'guarded':count >= 12, 'regression':candidate > baseline + max_regression*max(abs(baseline), 1e-12)})
    accepted = clusters >= 20 and interval[0] > 0 and all(s['guarded'] and not s['regression'] for s in slices)
    return {'accepted':bool(accepted), 'baseline':aggregate(a), 'candidate':aggregate(b),
            'interval':interval, 'confidence':.95, 'clusters':clusters, 'groups':slices,
            'max_regression':max_regression, 'comparisons':1,
            'method':'Paired feature-cluster percentile bootstrap, 1000 resamples; one candidate frozen before test',
            'status':'conditional_on_this_split_and_unknown_uploaded_training_history',
            'reason':'Independent gain and group guards passed' if accepted else 'Improvement not confirmed; original retained'}
