"""Independently reconcile CSR edits, denominators and fixed-policy controls."""
import argparse
import json
from pathlib import Path

import numpy as np

from ci26_gate_check import counts, digest, reconcile


METRICS = ('Act_mF1', 'Act_oF1', 'Exp_mF1', 'Exp_oF1')
READS = ('hi', 'lo', 'detail', 'hi_lo', 'hi_wrong', 'hi_alien', 'null')
SIZES = dict(ridge=1002, proposal=3000, approval=3000, route=1500)


def verify(path, reference):
    raw = json.loads(path.read_bytes())
    ref = json.loads(reference.read_bytes())
    if any(raw[k] != ref[k] for k in ('identity', 'base', 'tag', 'calibration', 'seed', 'names')):
        raise ValueError('Not the same frozen endpoint or rows')
    if raw['steps'] != 100 or raw['batch'] != 6 or set(raw['names']) != set(SIZES):
        raise ValueError('Unexpected protocol')
    expected = {'ci26_' + name + '.py' for name in ('csr_trial', 'csr', 'csr_gate', 'native_read',
                'dmrf', 'dmrf_trial', 'factor_bank', 'factor_strength', 'net_gate', 'transport')}
    if set(raw['inputs']) != expected:
        raise ValueError('Incomplete executable manifest')
    for name, sha in raw['inputs'].items():
        if digest(Path(__file__).with_name(name)) != sha:
            raise ValueError('Source mismatch: ' + name)
    seen, sources = set(), {}
    for role, n in SIZES.items():
        names = raw['names'][role]
        ids = {Path(x).stem.split('_')[0] for x in names}
        hist = np.asarray(raw['counts'][role])
        if len(names) != n or len(set(names)) != n or (seen & ids):
            raise ValueError('Source overlap or wrong size: ' + role)
        if hist.shape != (6,) or hist.dtype.kind not in 'iu' or (hist < 0).any() or hist.sum() != n:
            raise ValueError('Bad window histogram')
        if role in ('ridge', 'proposal') and (hist != n//6).any():
            raise ValueError('Unbalanced training windows')
        seen.update(ids)
        sources[role] = len(ids)
    g = np.asarray([raw['grad'][k] for k in ('hi', 'lo', 'detail')])
    if g.shape != (3, 2) or not (np.isfinite(g) & (g > 0)).all():
        raise ValueError('Missing projection gradient')
    result = raw['results']
    scores = result['scores']
    zero = scores['zero']
    np.testing.assert_array_equal(counts(zero), counts(ref['results']['legacy']['scores']['zero']))
    n = SIZES['route']
    groups = np.asarray(result['group_count'])
    bought = n - result['stopped']
    if not (0 <= bought <= n and groups.shape == (6,) and (groups >= 0).all() and groups.sum() == bought):
        raise ValueError('Invalid routing counts')
    arms = {p+k for p in ('', 'forced_', 'direct_') for k in READS} | {'zero', 'pre', 'forced_pre'}
    if set(scores) != arms or np.any(result['initial_edits']['null']):
        raise ValueError('Missing controls or nonzero null proposals')
    out = {}
    for key, row in scores.items():
        if np.any(counts(row).sum(0) > n):
            raise ValueError('Impossible number of observations')
        edits = {task: reconcile(zero, row, task) for task in ('act', 'exp')}
        limit = n if key.startswith('forced_') else bought
        if key.endswith('null') or key == 'zero':
            limit = 0
        for task, vals in edits.items():
            if vals['correct'] + vals['harmed'] > limit:
                raise ValueError('Edit budget exceeded: ' + key)
            if key in (*READS, 'pre') and np.any(np.asarray(row[task+'_by_class']) >
                                                 scores['forced_'+key][task+'_by_class']):
                raise ValueError('A stopped read made an edit')
        out[key] = edits
    delta = {}
    for k in ('zero', 'pre', 'lo', 'hi_lo', 'hi_wrong', 'hi_alien', 'detail'):
        delta[k] = [scores['hi'][j] - scores[k][j] for j in METRICS]
        interval = np.asarray(result['intervals'][k]['interval975'])
        if interval.shape != (2, 2) or not np.isfinite(interval).all() or (interval[0] > interval[1]).any():
            raise ValueError('Invalid paired interval')
    for k in ('null', 'lo', 'hi_lo', 'hi_wrong', 'hi_alien', 'detail'):
        for t, mult in (('act', 6), ('exp', 21)):
            if result['effects'][k][t+'_all'][0] != n * mult:
                raise ValueError('Wrong candidate denominator')
    for k in ('zero', 'hi', 'pre', 'lo', 'detail', 'hi_lo', 'hi_wrong', 'hi_alien', 'direct_hi', 'forced_hi'):
        print(k, *(round(scores[k][j], 6) for j in METRICS), scores[k]['act'], scores[k]['exp'])
    return dict(input=digest(path), reference=digest(reference), source_counts=sources, bought=bought,
                metrics=METRICS, hi_minus=delta, results=out,
                scope='Counts and F1 independently reconstructed; paired intervals not reestimated. '
                      'This is a training-side diagnostic; reader fit and review sources are disjoint, '
                      'not independent of primary training. Perfect rejection is a hindsight bound only.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for arg in ('report', 'reference', 'dest'):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    verified = verify(args.report, args.reference)
    with args.dest.open('x', encoding='utf8') as stream:
        json.dump(verified, stream, indent=2, allow_nan=False)
