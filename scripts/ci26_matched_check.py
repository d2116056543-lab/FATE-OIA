"""Reconstruct bounded edits and compare the same paid read under two training exposures."""
import argparse
import json
from pathlib import Path

import numpy as np

from ci26_bpr_signal import compare
from ci26_net_gate import sigmoid
from ci26_outcome_check import digest, measure, paired, read


def check(path):
    root = path.parent
    r = json.loads(path.read_bytes())
    with np.load(path.with_suffix('.npz'), allow_pickle=False) as archive:
        d = dict(archive)
    reference = root/'ci26_joint12s_bpr_3600'
    meta = json.loads(reference.with_suffix('.json').read_bytes())
    verified = json.loads((root/(reference.name+'_verified.json')).read_bytes())
    with np.load(reference.with_suffix('.npz'), allow_pickle=False) as archive:
        prev = dict(archive)
    _, base = read(root/'ci26_joint12b_base_avg04_08')
    n, h, t = (300, 60, 60) if r['smoke'] else (3600, 1500, 4572)
    if ((r['fit'], r['held'], r['n']) != (n, h, t) or digest(path.with_suffix('.npz')) != r['archive']
            or r['parent'] != verified['archive'] or r['parent'] != digest(reference.with_suffix('.npz'))
            or r['base'] != meta['base'] or sum(r['labels'][:4]) != n or sum(r['labels'][4:]) != n):
        raise ValueError('Invalid run provenance')
    for k, v in r['inputs'].items():
        if Path(k).name != k or digest(Path(__file__).with_name(k)) != v:
            raise ValueError('Code drift: '+k)
    np.testing.assert_array_equal(d['names'][:h], prev['held_names'][:h])
    np.testing.assert_array_equal(d['names'][h:], base['names'][:t])
    np.testing.assert_array_equal(d['pair'][h:], prev['a_labels'][:t])
    np.testing.assert_array_equal(d['sites'][h:], prev['a_sites'][:t])
    labels = d['pair']
    old = np.r_[prev['held_old'][:h], base['b'][:t]]
    y = np.r_[prev['held_y'][:h], base['y'][:t]]
    g = np.array([Path(x).stem.split('_')[0] for x in d['names']])
    if set(g[:h]) & set(g[h:]) or len(set(d['names'])) != h+t:
        raise ValueError('Repeated rows or sources')
    idx = (np.arange(h+t)[:, None], labels)
    b, cost = old[idx], d['price']
    direction = np.where(b, -1., 1.)
    risk = sigmoid(direction*d['prior'])
    if not r['smoke']:
        ok = prev['first_price'] > 0
        np.testing.assert_allclose(risk[h:][ok], prev['first_pre_need'][ok], atol=1.e-10, rtol=0.)
        np.testing.assert_allclose(np.where(b, 1.-cost, cost)[h:][ok], prev['first_price'][ok], atol=1.e-10, rtol=0.)
    z = base['z'][:t].copy()
    p = base['p'][:t, :4].clip(1.e-12, 1.-1.e-12)
    z[:, :4] = np.log(p/(1.-p))
    cut = base['tau'].astype('f')
    m = z - np.log(cut/(1.-cut))
    np.testing.assert_array_equal(m >= 0, old[h:])
    allowed = np.abs(np.take_along_axis(m, labels[h:], 1)) < 1.5
    expected = {a+'_'+b for a in ('compact', 'native', 'topology') for b in ('selected', 'dense')}
    if set(r['coefficients']) != expected:
        raise ValueError('Missing factorial contrast')
    arms = {'initial': old.copy(), 'prior': old.copy()}
    reports = {'check': {}, 'test': {}}
    deltas = {'initial': None, 'prior': np.zeros_like(b, dtype=float)}
    for key in sorted(expected):
        tscale = np.asarray(r['coefficients'][key])
        if tscale.shape != (2,) or not np.isfinite(tscale).all() or ((tscale < 0) | (tscale > 2)).any():
            raise ValueError('Invalid fitted scale')
        for name in (key, key+'_sham'):
            deltas[name] = d[name]*tscale
    for key, delta in deltas.items():
        edits = d['edit_'+key]
        if edits.dtype != bool or edits.shape != (h+t, 2):
            raise ValueError('Invalid edits')
        post = d['prior'] + delta if delta is not None else d['prior']
        model = (sigmoid(post) >= cost) != b
        if delta is None:
            if edits.any():
                raise ValueError('Initial state modified')
        elif (edits & ~model).any() or not np.array_equal(edits[h:], model[h:] & allowed):
            raise ValueError('Unjustified edit: '+key)
        arms[key] = old.copy()
        arms[key][idx] ^= edits
        for role, sl in [('check', slice(h)), ('test', slice(h, None))]:
            q = measure(y[sl], arms[key][sl])
            np.testing.assert_allclose(q, r['scores'][role][key], atol=1.e-12, rtol=0.)
            reports[role][key] = {'score': q.tolist()}
            if key in ('prior', 'initial'):
                continue
            row = reports[role][key]
            for i, task in enumerate(('act', 'exp')):
                # Test raw discriminability even if the fitted shrinkage is zero.
                row[task] = compare(y[sl], old[sl], g[sl], labels[sl, i], risk[sl, i],
                    sigmoid(post[sl, i]*direction[sl, i]), d[key][sl, i]*direction[sl, i],
                    np.ones(len(y[sl]), bool))
    if set(arms) != set(r['scores']['test']) or set(arms) != set(r['scores']['check']):
        raise ValueError('Unexpected arm')
    reps = 0 if r['smoke'] else 5000
    def contrast(left, right):
        return paired(y[h:], arms[right][h:], arms[left][h:], np.ones(t, bool), g[h:], reps)
    pairs = {k+'_vs_'+other: contrast(k, other) for k in sorted(expected) for other in ('prior', k+'_sham')}
    for k in ('compact', 'native', 'topology'):
        pairs[k+'_exposure'] = contrast(k+'_dense', k+'_selected')
    return dict(parent=r['parent'], archive=r['archive'], smoke=r['smoke'], scores=reports, contrasts=pairs,
                scope='Test-only edits rebuilt from the original margins. Held-side counts are rescored, '
                      'but held margins were not retained. Matched ranks use the unscaled signed measurement. '
                      'CIs are exploratory, by source prefix, no correction for model selection.')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('path', type=Path)
    path = p.parse_args().path
    report = check(path)
    with path.with_name(path.stem+'_verified.json').open('x', encoding='utf8') as fp:
        json.dump(report, fp, indent=2, allow_nan=False)
    for key, result in report['scores']['test'].items():
        stats = [(x, result[x]['increment']['rate'], result[x]['mean_brier_reduction'])
                 for x in ('act', 'exp') if x in result]
        print(key, np.round(result['score'], 6), stats)
