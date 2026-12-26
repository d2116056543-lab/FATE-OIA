"""Frozen path transfer: distinguish model complementarity from predicate-only edits."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def margins(p, tau):
    p = np.asarray(p, float).clip(1e-12, 1.-1e-12)
    tau = np.asarray(tau, float)
    return np.log(p) - np.log1p(-p) - np.log(tau) + np.log1p(-tau)


def interventions(b, old):
    # Operate on calibrated margins for both tasks, without access to evaluation labels.
    full, off, null, donor = (old[:, i] for i in (0, 4, 5, 6))
    out = dict(base=b, paired=.75*b+.25*full, no_cross=.75*b+.25*off)
    gates = {}
    for name, on, ref in [('cross', full, off), ('donor', donor, off), ('all', full, null)]:
        change = (on >= 0) != (ref >= 0)
        diff = on-ref
        out[name] = b + .25*diff
        out[name+'_flip'] = b + .25*diff*change
        gates[name] = [int(change[:, s].sum()) for s in (slice(4), slice(4, 25))]
    return out, gates


def score(counts):
    hits, denom = np.split(counts, 2, -1)
    return np.stack([(2*hits[..., s]/np.maximum(1, denom[..., s])).mean(-1)
                     for s in (slice(4), slice(4, 25))], -1)


def source_groups(names):
    # Each donor is a reciprocal shift by 3 within a microbatch of 6. Join its source cluster.
    _, g = np.unique([Path(n).stem.split('_')[0] for n in names], return_inverse=True)
    g = g.ravel()
    donor = np.roll(np.arange(len(g)).reshape(-1, 6), 3, axis=1).ravel()
    require(not (g == g[donor]).any(), 'Overlapping source')
    for i, j in enumerate(donor):
        if i < j and g[i] != g[j]:
            g[g == g[j]] = g[i]
    require((g == g[donor]).all(), 'Grouping')
    return np.unique(g, return_inverse=True)[1].ravel()


def run(root, target):
    paths = [root/'ci29_margin01/paired.npz', root/'ci28_replay_predicate_paths01.npz']
    hashes = [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
    require(hashes == ['5e5d73c8073711eef5cd4358b61283d51c4be8f44801b591f2b75c61ae335382',
                       '0090e4a80aa7d571c4f6ee1b622679d77fc8e84cd2d8cd4be5bbd30c9172d027'], 'Archive')
    with np.load(paths[0], allow_pickle=False) as a, np.load(paths[1], allow_pickle=False) as h:
        y, tau, names = a['y'], a['tau'], a['names']
        require(len(set(names)) == len(names) == 4572 and all(np.array_equal(a[k], h[k]) for k in ['names','y']), 'Rows')
        require(h['arms'].tolist() == ['full','no_action_map','no_reason_map','no_grammar','no_cross','all_off','swap_cross'], 'Path order')
        cut = np.log(tau/(1.-tau))
        z, gates = interventions(a['base']-cut, margins(h['p'], h['tau']))
        require(np.allclose(z['paired'], a['rerun']-cut, rtol=0., atol=1e-10), 'Decoder mismatch')
        require(np.array_equal(z['paired'] >= 0, a['rerun'] >= cut), 'Predictions')
    g = source_groups(names)
    require(g.max() == 1627, 'Groups')
    ng = 1628
    result = dict(n=len(y), groups=ng, input=hashes, weight=.25, test='development', gates=gates,
                  arms={}, intervals={}, draws=5000, seed=27101, script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    flags = {k: v >= 0 for k, v in z.items()}
    data = np.concatenate([np.c_[f & y, f.astype(int)+y] for f in flags.values()], 1)
    sums = np.zeros((ng, data.shape[1]))
    np.add.at(sums, g, data)
    rng = np.random.default_rng(result['seed'])
    draws = np.vstack([rng.multinomial(ng, np.full(ng, 1./ng), size=100) @ sums for _ in range(50)])
    samples = score(draws.reshape(-1, len(z), 50))
    bootstrap = dict(zip(z, samples.transpose(1, 0, 2)))
    base = flags['base']
    for key, b in flags.items():
        tp = (y & b).sum(0)
        den = y.sum(0)+b.sum(0)
        f1 = 2*tp/np.maximum(1, den)
        changed = b != base
        row = dict(f1=[], correct=[], harm=[], equal_tp=[], per_label=f1.tolist())
        rank = np.argsort(-z[key], axis=0, kind='stable')
        top = (np.take_along_axis(y, rank, axis=0)*(np.arange(len(y))[:, None]<base.sum(0))).sum(0)
        for s in (slice(4), slice(4, 25)):
            row['f1'].extend([float(f1[s].mean()), float(2*tp[s].sum()/den[s].sum())])
            row['correct'].append(int((changed & (b == y))[:, s].sum()))
            row['harm'].append(int((changed & (b != y))[:, s].sum()))
            row['equal_tp'].append(int((top-(base & y).sum(0))[s].sum()))
        result['arms'][key] = row
        print(key, np.round(row['f1'], 6), row['correct'], row['harm'], row['equal_tp'], flush=True)
    pairs = [(q, 'base') for q in z if q != 'base'] + [('cross','donor'),('cross_flip','donor_flip'),('paired','no_cross')]
    for a,b in pairs:
        result['intervals'][a+' minus '+b] = np.percentile(bootstrap[a]-bootstrap[b],[2.5, 97.5],axis=0).T.tolist()
    target.mkdir(exist_ok=False)
    with (target/'verified.json').open('x', encoding='utf8') as f:
        json.dump(result, f, indent=2, allow_nan=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('target', type=Path)
    args = parser.parse_args()
    run(args.root, args.target)
