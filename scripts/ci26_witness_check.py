"""Verify intervention summaries against a frozen image list and signed confusion edits."""
import argparse
import json
from pathlib import Path

import numpy as np

from ci26_epoch_pairs import KEYS
from ci26_gate_check import counts, digest
from ci26_intervention_check import check_edits


def verify(report, reference, original=None):
    raw, ref = (json.loads(p.read_bytes()) for p in (report, reference))
    twin = 'reference' in raw
    stats = raw['results']
    rows = stats['scores']
    names = raw['names']
    n = len(names)
    if any(raw[key] != ref[key] for key in ('base', 'tag', 'identity', 'calibration')):
        raise ValueError('Changed model, calibration or run')
    if twin:
        if n not in (120, 3600) or raw['reference'] != digest(reference) or names != ref['names'][:n]:
            raise ValueError('Changed twin audit reference')
        other = {'original', 'mirror', 'pre', 'wrong', 'alien', 'no_private', 'no_grammar'}
        expected = other | {'fixed_'+k for k in other} | {'live', 'zero', 'null', 'static_reason'}
        scripts = {'twin_trial', 'twin', 'factor_bank', 'calibration_cross', 'transport', 'net_gate', 'path_audit'}
        mirror = np.asarray(stats['permutation'])
        np.testing.assert_array_equal(mirror, np.r_[0, 1, 3, 2, 4:13, 16:19, 13:16, 22:25, 19:22])
        choice = np.asarray(stats['changes'])
        if (choice.shape != (3,) or choice.sum() != n or np.any(choice<0) or
                len(stats['selected']) != 6 or sum(stats['selected']) != n-choice[0] or
                int(choice @ np.arange(3)) != sum(rows['live']['act']+rows['live']['exp'])):
            raise ValueError('Approval count mismatch')
        if n == 3600:
            np.testing.assert_array_equal(counts(rows['zero']), counts(ref['results']['scores']['live']))
    else:
        if n not in (60, 300, 1500) or names != ref['names']['route'][:n] or raw['seed'] != ref['seed']:
            raise ValueError('Changed complementary scene population')
        expected = {'zero','live','wrong','donor','local','context','full','shuffle','null','pre'}
        scripts = {'pccd_trial','pccd','pccd_score','csr','dmrf','dmrf_trial','transport','factor_strength',
                   'factor_bank','native_read','net_gate','calibration_cross'}
        if n == 1500:
            np.testing.assert_array_equal(counts(rows['zero']), counts(ref['results']['scores']['zero']))
        if (len(stats['hist']) != 6 or sum(stats['hist']) != n or not 0 < stats['blocks'] <= stats['sources']
                or stats['intervention_cost'] != 2 or stats['audit_cost'] != 24
                or any(not 0 <= area <= .250001 for area in stats['area'])):
            raise ValueError('Invalid mask, groups or acquisition cost')
    sources = {Path(p).stem.split('_')[0] for p in names}
    if (len(set(names)) != n or len(sources) != stats['sources'] or len(stats['folds']) != 5 or
            sum(stats['folds']) != n or min(stats['folds']) <= 0 or set(rows) != expected or
            set(stats['intervals']) != expected-{'live'} or set(raw['inputs']) != {'ci26_'+k+'.py' for k in scripts}):
        raise ValueError('Missing input, fold or control')
    for name, sha in raw['inputs'].items():
        path = Path(__file__).with_name(name)
        if original is not None and name in ('ci26_pccd.py', 'ci26_pccd_score.py'):
            path = original/(path.stem+'_before_flat_guard.py')
        if digest(path) != sha:
            raise ValueError('Code fingerprint mismatch: '+name)
    out = dict(input=digest(report), reference=digest(reference), n=n, sources=len(sources), metric_order=KEYS,
               edits_order=['recover FN','add FP','remove FP','lose TP'], confusion_order=['TP','FP','FN'],
               scope='Training images seen by primary. Aggregate folds checked; per-source disjointness '
                     'and row budgets are runtime assertions. Intervals not independently re-estimated.', arms={})
    for k, row in rows.items():
        result = check_edits(rows['zero'], row, n)
        edits = np.asarray(result['edits'])
        if (k in ('null','zero') and edits.any()) or (k == 'static_reason' and edits[:4].any()):
            raise ValueError('Control changed an unauthorized output')
        budget = n-choice[0] if k.startswith('fixed_') else n
        if k != 'static_reason' and max(edits[:4].sum(), edits[4:].sum()) > budget:
            raise ValueError('More edits than queries')
        if k != 'live':
            interval = np.asarray(stats['intervals'][k]['interval975'])
            if interval.shape != (2, 2) or not np.isfinite(interval).all() or (interval[0] > interval[1]).any():
                raise ValueError('Invalid interval')
        out['arms'][k] = result
        print(k, *(round(row[key],6) for key in KEYS),
              *((result[t]['correct'], result[t]['harmed']) for t in ('act','exp')))
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for field in ('report', 'reference', 'dest'):
        parser.add_argument(field, type=Path)
    parser.add_argument('--original', type=Path)
    args = parser.parse_args()
    out = verify(args.report, args.reference, args.original)
    with args.dest.open('x', encoding='utf8') as f:
        json.dump(out, f, indent=2, allow_nan=False)
