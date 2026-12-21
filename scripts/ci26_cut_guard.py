"""Group-held-out reason thresholds. No model tuning or test labels in this module."""
import numpy as np


def _arrays(p, y, groups):
    p, y, groups = np.asarray(p, float), np.asarray(y), np.asarray(groups)
    if (p.ndim != 2 or p.shape != y.shape or not p.size or groups.shape != (len(y),)
            or not np.isin(y, [0, 1]).all() or not np.isfinite(p).all()
            or (p < 0).any() or (p > 1).any()):
        raise ValueError('Expected finite, aligned probabilities, binary targets and source IDs')
    return p, y.astype(bool), groups


def fold_ids(groups, k=5):
    # Assign whole sources, balancing row counts without using labels or input order.
    _, index, sizes = np.unique(groups, return_inverse=True, return_counts=True)
    if len(sizes) < 2 or k < 2:
        raise ValueError('Need at least two sources')
    loads = np.zeros(min(k, len(sizes)), dtype=int)
    ids = np.empty(len(sizes), dtype=int)
    for i in np.argsort(-sizes, kind='stable'):
        ids[i] = loads.argmin()
        loads[ids[i]] += sizes[i]
    return ids[index.reshape(-1)]


def fit_cuts(p, y):
    # Same 197 candidate cut points as the original reason calibration.
    grid = np.linspace(.01, .99, 197)
    cuts = []
    for prob, truth in zip(p.T, y.T):
        count = len(prob) - np.searchsorted(np.sort(prob), grid)
        hit = truth.sum() - np.searchsorted(np.sort(prob[truth]), grid)
        cuts.append(grid[np.argmax(2 * hit / np.maximum(1, count + truth.sum()))])
    return np.asarray(cuts, np.float32).astype(float)


def source_oof(p, y, groups):
    p, y, groups = _arrays(p, y, groups)
    f = fold_ids(groups)
    cuts = np.empty_like(p)
    for j in np.unique(f):
        fit = f != j
        cuts[~fit] = fit_cuts(p[fit], y[fit])
    return cuts, f


def scores(y, b):
    hits = 2 * (y & b).sum(0)
    den = y.sum(0) + b.sum(0)
    return [float((hits / np.maximum(den, 1)).mean()), float(hits.sum() / max(1, den.sum()))]


def guard(y, b, candidate, groups):
    b, y, groups = _arrays(b, y, groups)
    c, _, _ = _arrays(candidate, y, groups)
    if not np.isin(b, [0, 1]).all() or not np.isin(c, [0, 1]).all():
        raise ValueError('Need binary decisions')
    b, c = b.astype(bool), c.astype(bool)
    tp, tc = (y & b).sum(0), (y & c).sum(0)
    den, dc = y.sum(0) + b.sum(0), y.sum(0) + c.sum(0)
    # With a shared reference denominator these integer margins add exactly across labels.
    micro = (tc - tp) * den.sum() - tp.sum() * (dc - den)
    macro = tc * den - tp * dc
    selected = (macro > 0) & (micro >= 0)
    pred = np.where(selected, c, b)
    return dict(selected=selected, pred=pred, macro_margin=macro, micro_margin=micro,
                before=scores(y, b), after=scores(y, pred))


def optimize(p, y, groups, prior):
    p, y, groups = _arrays(p, y, groups)
    prior = np.asarray(prior, float)
    if prior.shape != (p.shape[1],) or not ((prior > 0) & (prior < 1)).all():
        raise ValueError('Expected a valid prior for each reason')
    oof, folds = source_oof(p, y, groups)
    full = fit_cuts(p, y)
    b = p >= prior
    check = guard(y, b, p >= oof, groups)
    refit = guard(y, b, p >= full, groups)
    selected = check['selected'] & refit['selected']
    cuts = np.where(selected, full, prior)
    oof_pred = np.where(selected, p >= oof, b)
    return dict(cuts=cuts, selected=selected, before=scores(y, b), after=scores(y, p >= cuts),
                screened_oof=scores(y, oof_pred), folds=folds,
                micro_margin=check['micro_margin'], macro_margin=check['macro_margin'])


def nested(p, y, groups, prior):
    # The outer sources influence neither threshold fitting nor label acceptance.
    p, y, groups = _arrays(p, y, groups)
    f = fold_ids(groups)
    cuts = np.zeros_like(p)
    for j in np.unique(f):
        fit = f != j
        cuts[~fit] = optimize(p[fit], y[fit], groups[fit], prior)['cuts']
    return cuts, f
