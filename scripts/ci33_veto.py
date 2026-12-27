"""Group-held-out test of negative predicate messages, using one network per image."""
import argparse
from pathlib import Path

import numpy as np

import ci30_audit as audit
import ci30_predicate as dec
import ci33_axis as axis
import ci33_conditional as cond
from ci33_moments import SETS, grammar, population
from ci33_verify import score
from ci33_witness_verify import archive

ARMS = ('direct', 'missing', 'joint', 'no_predicate')
SEED = 626131


def observations(z, flip, spec):
    raw = dec.signed_readout(z, flip, spec['edges'], spec['prior'], mode='mirror_only')
    final = axis.read(z, flip, spec)
    cut = dec.logit(spec['tau'])
    veto = (raw[:, 2:4] >= cut[2:4]) & (final[:, 2:4] < cut[2:4])
    x = []
    for j, *rs in SETS[2:]:
        a = raw[:, j] - cut[j]
        b = raw[:, 5-j] - cut[5-j]
        p = dec.sigmoid(raw[:, rs])
        pos, neg = p[:, :3], p[:, 3:]
        gap = abs(dec.sigmoid(z[:, rs])-dec.sigmoid(flip[:, dec.PI[rs]]))
        x.append(np.column_stack([a.clip(-4, 4), b.clip(-4, 4), j-2+0.*a,
                                  dec.sigmoid(raw[:, :2]), abs(z[:, j]-flip[:, 5-j]).clip(0, 4),
                                  final[:, j]-raw[:, j], p, pos.sum(1), neg.sum(1),
                                  neg.max(1), (1.-p).prod(1), gap.mean(1), gap.max(1)]))
    return np.stack(x, 1), raw, final, veto


def regress(features, y):
    # Pooled left/right design. The intercept is unpenalized; no test moments are used.
    mean = features.mean(0)
    scale = np.maximum(features.std(0), .05)
    x = np.c_[np.ones(len(y)), ((features-mean)/scale).clip(-4., 4.)]
    assert 0 < y.sum() < len(y)
    beta = np.zeros(x.shape[1]); ridge = 12.*np.eye(len(beta)); ridge[0, 0] = 0.
    for _ in range(30):
        p = dec.sigmoid(x@beta)
        h = (x.T*(p*(1.-p)))@x + ridge
        step = np.linalg.solve(h, x.T@(p-y)+ridge@beta)
        beta -= step
        if np.linalg.norm(step) < 1.e-8:
            break
    assert np.isfinite(beta).all() and np.linalg.norm(step) < 1.e-6
    return dict(mean=mean.tolist(), scale=scale.tolist(), beta=beta.tolist())


def probability(x, rec):
    beta = np.asarray(rec['beta'])
    return dec.sigmoid(((x-rec['mean'])/rec['scale']).clip(-4., 4.)@beta[1:]+beta[0])


def fit(x, y, final, tau):
    # Missing is a supervision state, never an assertion about the scene.
    target = y[:, 2:4].ravel().astype(float)
    missing = np.stack([~y[:, rs].any(1) for _, *rs in SETS[2:]], 1).ravel()
    s = final[:, 2:4] >= dec.logit(tau)[2:4]
    cutoff = (s & y[:, 2:4]).sum(0)/(s.sum(0)+y[:, 2:4].sum(0))
    t = x.reshape(len(target), -1)
    return dict(missing=regress(t, missing.astype(float)), direct=regress(t, target),
                absent=regress(t[missing], target[missing]), present=regress(t[~missing], target[~missing]),
                no_predicate=regress(t[:, :6], target), cutoff=cutoff.tolist())


def policy(x, veto, model):
    missing = probability(x, model['missing'])
    joint = missing*probability(x, model['absent'])+(1.-missing)*probability(x, model['present'])
    # Restore the original action only if there was an actual veto. Relative to a
    # fixed reference F1, an added positive is profitable in expectation at p > F1/2.
    return {'joint':veto & (joint > model['cutoff']), 'missing':veto & (missing > .5),
            'direct':veto & (probability(x, model['direct']) > model['cutoff']),
            'no_predicate':veto & (probability(x[:, :, :6], model['no_predicate']) > model['cutoff'])}


def result(obs, gates, y, g, tau):
    _, raw, final, veto = obs
    rows = {}
    for key, gate in gates.items():
        assert not (gate & ~veto).any()
        z = final.copy(); z[:, 2:4] = np.where(gate, raw[:, 2:4], z[:, 2:4])
        assert np.array_equal(z[:, 4:], final[:, 4:])
        np.testing.assert_array_equal((z[:, 2:4] >= dec.logit(tau)[2:4]) ^
                                      (final[:, 2:4] >= dec.logit(tau)[2:4]), gate)
        rows[key] = z
    table = score(final, rows, y, g, np.asarray(tau))
    for k, r in table['scores'].items():
        print(k, np.round(r['f1'], 7), 'fix/harm', r['corrected'][0], r['harmed'][0],
              'equal TP', r['equal_tp'][0], 'interval', r['delta_ci'][0], flush=True)
    return dict(n=len(y), groups=len(set(g)), veto=veto.sum(0).tolist(),
                veto_errors=(veto & y[:, 2:4]).sum(0).tolist(), **table)


def load_pilot(data):
    _, meta, y, g, n = cond.load(data, 'outer')
    _, _, q, _ = archive(data/'ci29_ci33fine01', y, n, np.array(meta['tau']))
    spec = dict(groups=grammar(population(data, 'outer'))[:2], mirror=.25, edges=q['edges'].tolist(),
                prior=q['prior'].tolist(), reflect=dec.PI.tolist(), tau=meta['tau'])
    obs = observations(q['paired_native'], q['paired_flip'], spec)
    return obs, y, g, n, spec['tau']


def evaluate(data, root):
    obs, y, g, names, tau = load_pilot(data)
    x, raw, final, veto = obs
    labels, group = np.unique(g, return_inverse=True)
    fold = np.random.default_rng(SEED).permutation(len(labels))[group.reshape(-1)] % 5
    gates = {k:np.zeros_like(veto) for k in ARMS}; stats = []
    for i in range(5):
        ix = fold == i; tr = ~ix
        assert not set(g[ix]) & set(g[tr])
        model = fit(x[tr], y[tr], final[tr], tau)
        decisions = policy(x[ix], veto[ix], model)
        for k in ARMS:
            gates[k][ix] = decisions[k]
        sel = decisions['joint']
        stats.append(dict(n=int(ix.sum()), fixed=int((sel & y[ix, 2:4]).sum()),
                          harmed=int((sel & ~y[ix, 2:4]).sum())))
    table = result(obs, gates, y, g, tau)
    a = table['scores']['joint']
    advance = (a['f1'][0] > table['baseline']['f1'][0] and a['equal_tp'][0] >= 0 and
               a['f1'][0] > table['scores']['no_predicate']['f1'][0] and a['f1'][1] >= table['baseline']['f1'][1])
    print('folds', stats, 'eligible', advance, 'base', table['baseline']['f1'])
    root.mkdir(exist_ok=True)
    audit.save(root/'pilot.json', dict(table, folds=stats, primary='joint', advance=bool(advance),
               independent_test=False, code=audit.sha(Path(__file__)),
               archive=audit.sha(data/'ci29_ci33fine01'/'pred.npz')))
    if advance:
        model = fit(x, y, final, tau)
        for ids in np.array_split(np.random.default_rng(SEED).permutation(len(y)), 17):
            for k, v in policy(x[ids], veto[ids], model).items():
                np.testing.assert_array_equal(v, policy(x, veto, model)[k][ids])
        audit.save(root/'policy.json', model)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--root', type=Path, required=True)
    evaluate(**vars(parser.parse_args()))
