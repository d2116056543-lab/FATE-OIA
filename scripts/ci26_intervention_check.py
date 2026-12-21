"""Reconstruct frozen-path interventions from signed edits, not headline F1."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from ci26_epoch_pairs import KEYS, verify
from ci26_gate_check import counts, digest, reconcile
from ci26_risk_shift import cells, profile, standardize


def check_edits(base, row, n):
    tp, fp, fn = counts(base)
    edits = np.asarray(row['act_by_class'] + row['exp_by_class'])
    if edits.shape != (25, 4) or edits.dtype.kind not in 'iu' or np.any(edits < 0):
        raise ValueError('Invalid signed edits')
    if np.any(edits > np.stack((fn, n-tp-fp-fn, fp, tp), 1)):
        raise ValueError('Edited more observations than exist')
    out = {task: reconcile(base, row, task) for task in ('act', 'exp')}
    t, p, f = counts(row)
    score = 2*t/np.maximum(2*t+p+f, 1)
    np.testing.assert_allclose(score, row['per_class'], atol=1.e-12, rtol=0)
    out.update(edits=edits.tolist(), confusion=counts(row).T.tolist(),
               delta_per_class=(score-np.asarray(base['per_class'])).tolist(),
               delta=[row[k]-base[k] for k in KEYS])
    return out


def risk(table, n):
    if (table.shape != (25, 2, 7, 2) or table.dtype.kind not in 'iu' or (table < 0).any()
            or np.any(table[..., 1] > table[..., 0]) or np.any(table[..., 0].sum((1, 2)) != n)):
        raise ValueError('Incomplete or invalid risk counts')
    return dict(overall=profile(table), by_label=[dict(near=entry[:, :3].sum((0, 1)).tolist(),
                reachable=entry[:, :6].sum((0, 1)).tolist()) for entry in table])


def evidence(report, ref, test=None):
    raw, old = (json.loads(path.read_bytes()) for path in (report, ref))
    score = raw['results']['scores']
    names = raw['names']
    paths = test is not None
    base, n = ('live', 3600) if paths else ('zero', 1500)
    if len(names) != n or len(set(names)) != n or raw['identity'] != old['identity']:
        raise ValueError('Invalid identity or image membership')
    if paths:
        expected = {b+'_'+k for b in ('action_local', 'action_reason', 'reason_private', 'reason_grammar')
                    for k in ('removed', 'donor')} | {'live', 'neither_prior', 'no_predicate_prior', 'no_action_prior'}
        files = ('path_audit', 'risk_shift', 'transport')
    else:
        expected = {'zero', 'replay', 'detail', 'reversed', 'high', 'low', 'displaced', 'donor'}
        files = ('native_transfer', 'csr', 'dmrf_trial', 'native_read', 'factor_strength', 'transport')
    if set(score) != expected or set(raw['inputs']) != {'ci26_'+k+'.py' for k in files}:
        raise ValueError('Incomplete intervention or source manifest')
    for name, sha in raw['inputs'].items():
        if digest(Path(__file__).with_name(name)) != sha:
            raise ValueError('Source mismatch: '+name)
    out = dict(input=digest(report), reference=digest(ref), n=n, base=base, metric_order=KEYS,
               edits_order=['recover FN', 'add FP', 'remove FP', 'lose TP'], confusion_order=['TP', 'FP', 'FN'],
               scope='Training-side changes relative to fixed reference; not retraining. Intervals not re-estimated.')
    out['arms'] = {}
    for key, row in score.items():
        r = check_edits(score[base], row, n)
        e = np.asarray(r['edits'])
        if key in (base, 'replay') and e.any():
            raise ValueError('Nonzero negative control')
        if paths and (e[4:] if key.startswith('action_') else e[:4]).any():
            raise ValueError('Unintended cross-task edit')
        out['arms'][key] = r
        print(key, *(round(row[k], 6) for k in KEYS),
              *((r[t]['correct'], r[t]['harmed']) for t in ('act', 'exp')))
    if not paths:
        if (names != old['names']['route'] or raw['results']['windows'] != old['counts']['route'] or
                any(raw[k] != old[k] for k in ('base', 'tag', 'seed', 'calibration'))):
            raise ValueError('Region, row or snapshot mismatch')
        np.testing.assert_array_equal(counts(score[base]), counts(old['results']['scores']['zero']))
        return out
    if hashlib.sha256(json.dumps(names).encode()).hexdigest() != old['order']:
        raise ValueError('Training order changed')
    meta = json.loads(test.with_suffix('.json').read_bytes())
    with np.load(test.with_suffix('.npz'), allow_pickle=False) as tab:
        data = {k: tab[k] for k in ('names', 'y', 'b', 'p', 'tau', 'spent')}
    if (verify(meta, data)['endpoint'] != 'initial' or meta['calibration'] != raw['calibration'] or
            meta['tag'] != raw['tag'] or data['spent'].any() or set(names) & set(data['names'])):
        raise ValueError('Wrong test endpoint or overlap')
    current = np.asarray(raw['counts'])
    after = cells(data['y'], data['p'], data['tau'])[0]
    tp, fp, fn = counts(score[base])
    np.testing.assert_array_equal(current[..., 1].sum(2), np.stack((fn, fp), 1))
    np.testing.assert_array_equal(current[:, 1, :, 0].sum(1), tp+fp)
    out.update(train=risk(current, n), previous=risk(np.asarray(old['counts']), n),
               test=risk(after, len(data['y'])), standardized=standardize(current, after),
               test_sha=digest(test.with_suffix('.npz')))
    print('risk', out['standardized'])
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for key in ('report', 'reference', 'dest'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--test', type=Path)
    args = parser.parse_args()
    result = evidence(args.report, args.reference, args.test)
    with args.dest.open('x', encoding='utf8') as f:
        json.dump(result, f, allow_nan=False, indent=2)
