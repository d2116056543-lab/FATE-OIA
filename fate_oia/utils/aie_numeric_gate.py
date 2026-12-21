'''Exploratory screen on aligned, fixed training-side outcomes, never an optimizer.'''
import numpy as np


REQUIRED = ('zero', 'live', 'static', 'wrong_feedback', 'wrong_question', 'wrong_content')


def f1_values(y, pred, weights):
    tp2 = weights @ (2. * (y & pred))
    den = weights @ (y.astype(float) + pred)
    row = []
    for s in (slice(4), slice(4, 25)):
        row.extend([(tp2[:, s] / np.maximum(1, den[:, s])).mean(1),
                    tp2[:, s].sum(1) / np.maximum(1, den[:, s].sum(1))])
    return np.stack(row, 1)


def screen(prefix, truth, outcomes, costs, *, reps=5000, seed=24251):
    '''Costs count charged reads on a matched schedule. Latency is a separate endpoint.'''
    y = np.asarray(truth)
    if y.ndim != 2 or y.shape[1] != 25 or y.dtype.kind != 'b' or len(y) < 2:
        raise ValueError('Expected a binary N x 25 table')
    n = len(y)
    if len(prefix) != n or len(set(prefix)) != n or not all(str(p).strip() for p in prefix):
        raise ValueError('Exactly one aligned training sample per prefix is required')
    if not {'zero', 'live'} <= set(outcomes) or set(outcomes) != set(costs):
        raise ValueError('Require zero, live and corresponding costs for all arms')
    if type(reps) is not int or reps < 1:
        raise ValueError('Missing paired resamples')
    if not set(outcomes) <= set(REQUIRED):
        raise ValueError('Unknown arm')
    bits = {key: np.asarray(value) for key, value in outcomes.items()}
    spend = {key: np.asarray(value) for key, value in costs.items()}
    for name, x in bits.items():
        cost = spend[name]
        if x.shape != y.shape or x.dtype.kind != 'b':
            raise ValueError('Malformed decisions: '+name)
        if cost.shape != (n,) or cost.dtype.kind not in 'iu' or (cost < 0).any():
            raise ValueError('Invalid cost: '+name)
        if name == 'zero' and cost.any():
            raise ValueError('Stop must incur no additional reads')
        if name != 'zero' and not np.array_equal(cost, spend['live']):
            raise ValueError('Unmatched read schedule: '+name)
        if np.any(x[cost == 0] != bits['zero'][cost == 0]):
            raise ValueError('A zero-cost step must preserve the full zero-read decision')
    values = {k: f1_values(y,x,np.ones((1,n)))[0] for k,x in bits.items()}
    rng = np.random.default_rng(seed)
    diffs = {k: [] for k in bits if k != 'live'}
    for start in range(0, reps, 128):
        w = rng.multinomial(n, np.full(n, 1/n), size=min(128,reps-start))
        live = f1_values(y, bits['live'], w)
        for k, d in diffs.items():
            d.append(live - f1_values(y, bits[k], w))
    comparisons = {}
    for k, d in diffs.items():
        delta = values['live']-values[k]
        ci = np.quantile(np.concatenate(d), [.0125,.9875], axis=0)
        macros = delta[[0,2]]
        point = (macros >= .005).all() if k == 'zero' else (macros > 0).all()
        comparisons[k] = dict(delta=delta.tolist(), interval_975=ci.tolist(),
            macro_point=bool(point), macro_lower_positive=bool((ci[0,[0,2]] > 0).all()),
            overall_noninferior_point=bool((delta[[1,3]] >= 0).all()))
    missing = sorted(set(REQUIRED)-set(bits))
    absent = np.flatnonzero(~y.any(0)).tolist()
    passed = not missing and not absent and all(
        r['macro_point'] and r['macro_lower_positive'] and (k != 'zero' or r['overall_noninferior_point'])
        for k,r in comparisons.items())
    return dict(n=n, missing_controls=missing, absent_positive_labels=absent, metrics={k:x.tolist() for k,x in values.items()},
                live_minus=comparisons, numerical_screen_only=passed, resamples=reps, seed=seed)
