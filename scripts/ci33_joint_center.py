"""Separate classwise shifts, multi-view energy mixing and signed conditional state effects."""
import argparse
import json
from pathlib import Path

import numpy as np

import ci30_audit as audit
import ci30_predicate as dec
import ci33_axis as axis
import ci33_conditional as cond
from ci33_moments import grammar, population
from ci33_verify import score
from ci33_witness_verify import archive

STATES = audit.STATES
FLIP_STATE = STATES[:, dec.PI[:4]] @ (1 << np.arange(4))
assert np.array_equal(FLIP_STATE[FLIP_STATE], np.arange(16))


def readouts(z, flip, spec, energy=None, reflect=None):
    ref = axis.read(z, flip, spec)
    raw = dec.signed_readout(z, flip, spec['edges'], spec['prior'], mode='mirror_only')
    w = np.asarray(spec['edges']); pi = np.asarray(spec['prior'], dtype=float)[4:]
    mass = np.logaddexp(0., raw[:, 4:]); mean = -np.log1p(-pi)
    centered = mass-mean
    np.testing.assert_allclose(raw[:, :4]+mass@w.T, ref[:, :4], atol=1.e-12, rtol=0)
    def action(a):
        return np.c_[a, ref[:, 4:]]
    margin = ref[:, :4]-mean@w.T
    np.testing.assert_allclose(margin, raw[:, :4]+centered@w.T, atol=1.e-12, rtol=0)
    answers = dict(base=ref, margin=action(margin))
    if energy is None:
        return answers
    for a, b in [(z, energy), (flip, reflect)]:
        np.testing.assert_allclose(dec.marginal(b, STATES), a[:, :4], atol=1.e-5, rtol=0)
    mixed = .75*energy+.25*reflect[:, FLIP_STATE]
    def change(d):
        return action(dec.marginal(mixed+d@STATES.T, STATES))
    asymmetric = centered.copy(); asymmetric[:, 15:] = np.maximum(0., centered[:, 15:])
    perm = np.random.default_rng(626131).permutation(21)
    answers.update(mix_only=action(dec.marginal(mixed, STATES)+mass@w.T),
                   uncentered=change(mass@w.T), centered=change(centered@w.T),
                   positive_only=change(asymmetric@w.T),
                   wrong_side=change(centered@w[:, dec.SIDE].T),
                   wrong_prior=change((mass-mean[perm])@w.T))
    return answers


def pilot(data, old):
    x, m, y, g, n = cond.load(data, 'outer'); tau = np.array(m['tau'])
    if old:
        path = data/'ci29_single_pilot02'/'outer.npz'
        assert audit.sha(path) == 'c4a157a4af4a486c0f3227ed23d989d7e3a182ae3ce121d54c83c7f2cef01294'
        spec = json.loads((data/'ci33_axis01'/'decoder.json').read_bytes())
        assert spec['parent'] == m['parent'] and spec['tau'] == m['tau']
        with np.load(path, allow_pickle=False) as f:
            for key, v in [('y', y), ('names', n), ('tau', tau), ('z', x['z']), ('flip', x['flip'])]:
                np.testing.assert_array_equal(f[key], v)
            u = [f[k].astype(float) for k in ('z', 'flip', 'energy', 'flip_energy')]
    else:
        path = data/'ci29_ci33fine01'/'pred.npz'
        _, _, q, _ = archive(path.parent, y, n, tau)
        spec = dict(groups=grammar(population(data,'outer'))[:2], mirror=.25, edges=q['edges'].tolist(),
                    prior=q['prior'].tolist(), reflect=dec.PI.tolist(), tau=m['tau'])
        u = [q['paired_native'], q['paired_flip']]
    rows = readouts(*u[:2], spec, *u[2:])
    check = readouts(u[0][[71]], u[1][[71]], spec, *(a[[71]] for a in u[2:]))
    base = rows.pop('base')
    for k, a in rows.items():
        np.testing.assert_array_equal(a[:, 4:], base[:, 4:])
        np.testing.assert_allclose(a[[71]], check[k], atol=1.e-12, rtol=0)
    out = score(base, rows, y, g, tau)
    for k, r in out['scores'].items():
        print(k, np.round(r['f1'], 7), r['equal_tp'], r['corrected'], r['harmed'], r['delta_ci'][0])
    assert out['scores']['margin']['equal_tp'] == [0, 0]
    return dict(out, n=len(n), groups=len(set(g)), energy_available=old, source=audit.sha(path),
                base_shift=(np.log1p(-np.asarray(spec['prior'], float)[4:])@np.asarray(spec['edges']).T).tolist())


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--data', type=Path, required=True)
    args = p.parse_args(); current = pilot(args.data, False); old = pilot(args.data, True)
    main = old['scores']['centered']['f1'][0]
    passes = main > max(old['baseline']['f1'][0], *(old['scores'][k]['f1'][0] for k in
                        ('uncentered', 'wrong_side', 'wrong_prior')))
    print('legacy screen only', passes)
    audit.save(args.data/'ci33_center_screen.json', dict(witness=current, legacy=old, legacy_pass=passes,
               code=audit.sha(Path(__file__)), development_used=False, witness_energy_tested=False))
