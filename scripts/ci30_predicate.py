"""Single SplitRead decision layer. No target, other network or batch statistics at inference."""
import numpy as np

PI = np.r_[0, 1, 3, 2, 4:13, 16:19, 13:16, 22:25, 19:22]
SIDE = PI[4:] - 4
AXES = ((slice(0, 3), slice(3, 9)), (slice(9, 12), slice(15, 18)), (slice(12, 15), slice(18, 21)))
OBS = ('z', 'flip', 'glob', 'flip_glob', 'match', 'mismatch', 'other', 'reverse', 'wrong', 'energy', 'flip_energy')


def logit(p):
    p = np.asarray(p, dtype=float)
    if not ((p > 0) & (p < 1)).all():
        raise ValueError('Invalid probability')
    return np.log(p) - np.log1p(-p)


def sigmoid(x):
    return 1. / (1. + np.exp(-np.clip(x, -80., 80.)))


def inputs(raw):
    d = {k:np.asarray(raw[k], dtype=float) for k in OBS}
    n = len(d['z'])
    for k, v in d.items():
        if not n or v.shape != (n, 16 if k.endswith('energy') else 25) or not np.isfinite(v).all():
            raise ValueError('Invalid observation: '+k)
    return d


def marginal(e, states):
    return np.stack([np.logaddexp.reduce(e[:, s == 1], axis=1) -
                     np.logaddexp.reduce(e[:, s == 0], axis=1) for s in states.T], axis=1)


def orient(d, flip):
    if not flip:
        return d['glob'][:, 4:], d['flip_glob'][:, 4:][:, SIDE], d['z'][:, 4:], d['flip'][:, 4:][:, SIDE]
    return d['flip_glob'][:, 4:], d['glob'][:, 4:][:, SIDE], d['flip'][:, 4:], d['z'][:, 4:][:, SIDE]


def gate(d, ref, variant):
    if variant == 'constant':
        return np.broadcast_to(ref['mean_gate'], (len(d['z']), 21))
    key = 'mismatch' if variant == 'misplaced' else 'match'
    return sigmoid(4 * (d[key][:, 4:] - ref['median']))


def coordinate(q, w, cut, scale):
    strength = w * np.maximum(q - cut, 0.)
    opposing = np.zeros_like(strength)
    for a, b in AXES:
        opposing[:, a] = strength[:, b].max(1, keepdims=True)
        opposing[:, b] = strength[:, a].max(1, keepdims=True)
    return q - scale * (1 - w) * np.tanh(opposing)


def relation(d, ref, flip, variant):
    g, u, z, f = orient(d, flip)
    w = gate(d, ref, variant)
    if flip:
        w = w[:, SIDE]
    bias = np.asarray(ref['offset'][int(flip)])
    corrected = z + .25 * (u - g - bias) + .25 * w * ((f - u) - (z - g))
    scale = 0. if variant in ('no_opposition', 'constant') else .30
    q = coordinate(corrected, w, logit(ref['tau'][4:]), scale)
    return q, w * (q - g)


def reference(raw, meta):
    """Estimate nuisance offsets on training images only, never on the scored batch."""
    d = inputs(raw)
    if not np.array_equal(meta['reflect'], PI):
        raise ValueError('Wrong label order')
    ref = {k:meta[k] for k in ('prior', 'tau', 'edges', 'states', 'parent')}
    ref['median'] = np.median(d['match'][:, 4:], axis=0).tolist()
    ref['mean_gate'] = gate(d, ref, 'live').mean(0).tolist()
    ref['offset'] = [(u-g).mean(0).tolist() for g,u,_,_ in (orient(d, False), orient(d, True))]
    ref['center'] = {}
    for kind in ('live', 'no_opposition', 'constant', 'misplaced'):
        ref['center'][kind] = [relation(d, ref, inv, kind)[1].mean(0).tolist() for inv in (False, True)]
    return ref


def energy_delta(d, ref, flip, delta):
    states = np.asarray(ref['states'], float)
    edges = np.asarray(ref['edges'], float)
    g = orient(d, flip)[0]
    e = d['flip_energy' if flip else 'energy']
    b = logit(ref['prior'][4:])
    support = (np.tanh(.5*(g + delta - b)) - np.tanh(.5*(g - b))) @ edges.T
    return marginal(e + support @ states.T, states) - marginal(e, states), support


def combine(a, b):
    return .75*a[:, :4] + .25*b[:, [0, 1, 3, 2]]


def signed_readout(native, mirror, edges, prior, *, mode='signed'):
    """Simultaneous messages: neither task is allowed to reuse its own message."""
    z, f = np.asarray(native, float), np.asarray(mirror, float)
    if z.ndim != 2 or z.shape[1] != 25 or z.shape != f.shape or not len(z):
        raise ValueError('Expected two N x 25 views')
    w = np.asarray(edges, float)
    if w.shape != (4,21) or not (np.count_nonzero(w,axis=0) == 1).all():
        raise ValueError('Need exactly one signed edge for each reason')
    if not all(np.isfinite(v).all() for v in (z, f, w)):
        raise ValueError('Nonfinite inputs')
    a = combine(z, f)
    # Log odds of a probability mixture, evaluated in log space even for extreme logits.
    r, s = z[:, 4:], f[:, PI[4:]]
    def mix(u, v):
        return np.logaddexp(np.log(.75) - np.logaddexp(0., -u), np.log(.25) - np.logaddexp(0., -v))
    evidence = mix(r,s) - mix(-r,-s)
    if mode == 'native_reason':
        evidence = r
    if mode == 'wrong_side':
        w = w[:, SIDE]
    if mode == 'wrong_polarity':
        w = np.abs(w)
    if mode == 'mirror_only':
        return np.c_[a, evidence]
    if mode not in ('signed','native_reason','wrong_side','wrong_polarity','no_a','no_r'):
        raise ValueError('Unknown readout')
    # softplus(r) = -log(1 - sigmoid(r)); silence has zero limiting vote.
    da = np.logaddexp(0., evidence) @ w.T
    pi = np.asarray(prior, float)[:4]
    if pi.shape != (4,) or not ((pi > 0) & (pi < 1)).all():
        raise ValueError('Invalid training prior')
    plus = -np.logaddexp(0., -a) - np.log(pi)
    minus = -np.logaddexp(0., a) - np.log1p(-pi)
    dr = plus @ np.maximum(w, 0) + minus @ np.maximum(-w, 0)
    return np.c_[a if mode == 'no_a' else a + da, evidence if mode == 'no_r' else evidence + dr]


def epec(d, ref, kind):
    first, second = [relation(d, ref, inv, kind) for inv in (False, True)]
    changes = [energy_delta(d, ref, i, (v[1]-ref['center'][kind][i]).clip(-2., 2.))
               for i, v in enumerate((first, second))]
    return first[0], combine(changes[0][0], changes[1][0]), combine(changes[0][1], changes[1][1])


def decode(raw, ref):
    d = inputs(raw)
    z, flip = d['z'], d['flip'][:, PI]
    action = combine(z, d['flip'])
    base = np.c_[action, z[:, 4:]]
    tta = .75*z + .25*flip
    out = {'base':base, 'plain':tta}
    for kind in ('live', 'constant', 'no_opposition', 'misplaced'):
        reason, delta, direct = epec(d, ref, kind)
        out[kind] = np.c_[action + .25*delta, reason]
        if kind == 'live':
            out['direct'] = np.c_[action + .25*direct, reason]
            out['no_write'] = np.c_[action, reason]
    # An address intervention holds all local values fixed at their native sites.
    out['exchange'] = .75*tta + .25*np.c_[combine(d['other'], d['reverse']), d['other'][:, 4:]]
    out['shift'] = .75*tta + .25*np.c_[combine(d['wrong'], d['reverse']), d['wrong'][:, 4:]]
    for k in ('signed','mirror_only','no_a','no_r','native_reason','wrong_side','wrong_polarity'):
        out[k] = signed_readout(z, d['flip'], ref['edges'], ref['prior'], mode=k)
    return out
