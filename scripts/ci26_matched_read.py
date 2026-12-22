"""Isolate information loss from label exposure with one identical paid observation."""
import numpy as np
from sklearn.model_selection import GroupKFold

from ci26_net_gate import logit, ref, ridge, sigmoid, standardize


def pool(raw):
    # [image, level, pole, center + four neighbors, channel]. No spatial averaging
    # before measuring the geometry of the two local neighborhoods.
    if raw.ndim != 5 or raw.shape[1:4] != (3, 2, 5) or not np.isfinite(raw).all():
        raise ValueError('Expected finite three-level bipolar measurements')
    v = raw / np.maximum(np.linalg.norm(raw, axis=-1, keepdims=True), 1.e-8)
    v = v.reshape(len(v), 3, 10, -1)
    gram = v @ v.swapaxes(-1, -2)
    i, j = np.triu_indices(10, 1)
    topology = gram[:, :, i, j].reshape(len(v), -1)
    native = v[:, -1].reshape(len(v), 2, 5, -1).mean(2).reshape(len(v), -1)
    return dict(native=native, topology=topology)


def _prior(z, fit, y):
    x = np.c_[np.ones(len(z)), standardize(z.clip(-9, 9), fit)]
    coef = np.stack([logit(x[fit], y[:, k].astype(float), z[fit, k], 180.) for k in range(25)], 1)
    return z + x @ coef, x


def _scores(x, alt, context, fit, rows, residual, labels):
    # One direction per target. Sparse and dense use the very same measurement
    # and target residual; only the training exposure mask differs.
    expected = context @ ridge(context[fit], x[fit], 120.)
    scale = (x[fit] - expected[fit]).std(0).clip(1.e-5)
    v = ((x[fit] - expected[fit]) / scale).clip(-4., 4.)
    live = ((x[rows] - expected[rows]) / scale).clip(-4., 4.)
    moved = ((alt[rows] - expected[rows]) / scale).clip(-4., 4.)
    chosen = (labels[fit, :, None] == np.arange(25)).any(1)
    ans = {}
    for key, mask in [('selected', chosen), ('dense', np.ones_like(chosen))]:
        count = mask.sum(0)
        w = v.T @ (residual * mask) / np.sqrt(np.maximum(count, 1) * v.shape[1])
        w[:, count < 12] = 0.
        ans[key] = np.take_along_axis(live @ w, labels[rows], 1)
        ans[key + '_sham'] = np.take_along_axis(moved @ w, labels[rows], 1)
    return ans


def fold(data, fit, rows, y):
    z = data['z'].astype(float)
    pair = data['pair']
    prior, x = _prior(z, fit, y)
    # Condition on the selected pair so the label routing itself is not an observation.
    context = np.c_[x, np.eye(25)[pair].sum(1)]
    residual = y - sigmoid(prior[fit])
    ans = {'prior': np.take_along_axis(prior[rows], pair[rows], 1)}
    for name in ('compact', 'native', 'topology'):
        result = _scores(data[name], data[name+'_sham'], context, fit, rows, residual, pair)
        ans.update({name+'_'+k: v for k, v in result.items()})
    return ans


def _slope(score, pre, y):
    # Fit a single nonnegative shrinkage coefficient per task on source-held-out
    # predictions. The location control always gets the factual coefficient.
    t = np.zeros(2)
    for _ in range(20):
        p = sigmoid(pre + score * t)
        grad = ((p-y)*score).sum(0) + 8.*t
        curv = (p*(1-p)*score**2).sum(0) + 8.
        t = np.clip(t - grad/curv, 0., 2.)
    return t


def predict(data, y, src):
    n = len(y)
    total = len(src)
    pair = data['pair']
    if (n < 100 or n >= total or y.shape != (n, 25) or y.dtype != bool or pair.shape != (total, 2)
            or set(src[:n]) & set(src[n:]) or any(k in data for k in ('y', 'target', 'label'))
            or (pair < 0).any() or (pair[:, 0] >= 4).any() or (pair[:, 1] < 4).any() or (pair >= 25).any()
            or any(len(v) != total or not np.isfinite(v).all() for v in data.values())):
        raise ValueError('Invalid inputs or overlapping sources')
    fit, rows = np.arange(n), np.arange(n, total)
    train = {k: v[:n] for k, v in data.items()}
    oof = {}
    for tr, val in GroupKFold(5).split(fit, groups=src[:n]):
        r = fold(train, tr, val, y[tr])
        for k, v in r.items():
            if k not in oof:
                oof[k] = np.full((n, 2), np.nan)
            oof[k][val] = v
    if any(not np.isfinite(v).all() for v in oof.values()):
        raise ValueError('Incomplete source cross-fit')
    out = fold(data, fit, rows, y)
    selected = np.take_along_axis(y, pair[:n], 1).astype(float)
    coef = {k: _slope(v, oof['prior'], selected) for k, v in oof.items()
            if k != 'prior' and not k.endswith('_sham')}
    old = data['m'] >= 0
    f, den = ref(y, old[:n])
    g = np.repeat([2*(y[:, sl] & old[:n, sl]).sum()/max(den[sl].sum(), 1.)
                   for sl in (slice(4), slice(4, 25))], [4, 21])
    b = np.take_along_axis(old[rows], pair[rows], 1)
    cost = np.where(b, np.minimum(f, g)[pair[rows]], np.maximum(f, g)[pair[rows]])*.5
    cost = cost.clip(.001, .999)
    active = np.abs(np.take_along_axis(data['m'][rows], pair[rows], 1)) < 1.5
    def changed(z):
        return active & ((sigmoid(z) >= cost) != b)
    edits = {'prior': changed(out['prior']), 'initial': np.zeros_like(b)}
    for k, t in coef.items():
        for arm in (k, k+'_sham'):
            edits[arm] = changed(out['prior'] + out[arm]*t)
    if any(not np.isfinite(v).all() for v in out.values()):
        raise ValueError('Nonfinite prediction')
    return out, coef, edits, cost
