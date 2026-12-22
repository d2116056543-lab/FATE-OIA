"""Post-hoc BPR mechanism audit; no threshold, label, or fit changes."""
import argparse
import json
from pathlib import Path

import numpy as np

from ci26_outcome_check import digest, paired, read
from ci26_score_sources import measure


def budget(score, eligible, count):
    ids = np.flatnonzero(eligible)
    if count < 0 or count > len(ids) or not np.isfinite(score[ids]).all():
        raise ValueError('Invalid budget or proposal')
    selected = ids[np.argsort(-score[ids], kind='stable')[:count]]
    return np.isin(np.arange(len(score)), selected)


def breakdown(y, old, data, turn, allowed):
    label = data[('a' if turn == 'first' else 'b') + '_labels']
    row = np.arange(len(label))[:, None]
    before, after, price, gain, step = (data[turn+'_'+s] for s in
        ('pre_need', 'post_need', 'price', 'change', 'step'))
    target = (old != y)[row, label]
    side = old[row, label]
    valid = (price > 0) & allowed[:, None]
    edit = (step != 0) & valid
    if (edit & ((gain <= 0) | (after <= price))).any():
        raise ValueError('Edit not justified by observation and price')
    stats = {}
    for j, name in enumerate(('act', 'exp')):
        for s, direction in enumerate(('add', 'drop')):
            view = valid[:, j] & (side[:, j] == s)
            for positive in (True, False):
                mask = view & (target[:, j] == positive)
                signal = mask & (gain[:, j] > 0)
                sufficient = signal & (after[:, j] > price[:, j])
                selected = mask & edit[:, j]
                new = selected & (before[:, j] <= price[:, j])
                key = '_'.join((name, direction, 'corrective' if positive else 'destructive'))
                stats[key] = dict(observed=int(mask.sum()), positive_gain=int(signal.sum()),
                                  clears_price=int(sufficient.sum()), edited=int(selected.sum()),
                                  required_new_content=int(new.sum()))
    evidence_only = edit & (before <= price)
    masks = {}
    for k, subset in [('granted', edit), ('decisive', evidence_only), ('pre_supported', edit & ~evidence_only),
                      ('could_fix', valid & target), ('no_harm_oracle', edit & target)]:
        mask = np.zeros_like(old)
        mask[row, label] = subset
        masks[k] = mask
    return stats, masks


def analyze(path, reps):
    ref, base = read(path.parent/'ci26_joint12b_base_avg04_08')
    meta = json.loads(path.with_suffix('.json').read_bytes())
    verified = json.loads(path.with_name(path.stem+'_verified.json').read_bytes())
    with np.load(path.with_suffix('.npz'), allow_pickle=False) as packed:
        d = dict(packed)
    if (meta['anchor'] != ref['sha256'] or meta['data'] != digest(path.with_suffix('.npz'))
            or verified['archive'] != meta['data'] or meta['n'] != len(d['names'])):
        raise ValueError('Unverified inputs')
    n = meta['n']
    np.testing.assert_array_equal(d['names'], base['names'][:n])
    src = np.array([Path(x).stem.split('_')[0] for x in d['names']])
    y, old = base['y'][:n], base['b'][:n]
    all_rows = np.ones(n, bool)
    elig, go = d['eligible'], d['go']
    same_count = budget(d['pre_value'], elig, int(go.sum()))
    np.testing.assert_array_equal(budget(d['value'], elig, int(go.sum())), go)
    first, a = breakdown(y, old, d, 'first', all_rows)
    second, b = breakdown(y, old, d, 'second', elig)
    one = old ^ a['granted']
    np.testing.assert_array_equal(one, old ^ d['edit_one_live'])
    np.testing.assert_array_equal(one ^ b['granted'], old ^ d['edit_two_live'])
    pred = {'initial': old, 'one': one, 'one_decisive': old ^ a['decisive'],
            'one_pre_supported': old ^ a['pre_supported'], 'one_pre': old ^ d['edit_one_pre']}
    routes = {}
    for k, mask in [('dynamic', go), ('equal_count_pre', same_count), ('all', elig), ('rejected', elig & ~go)]:
        pred[k] = one ^ (b['granted'] & mask[:, None])
        routes[k] = dict(n=int(mask.sum()), mean_predicted=float(d['value'][mask].mean()) if mask.any() else None,
                         incremental=paired(y, one, pred[k], all_rows, src, 0))
    np.testing.assert_array_equal(pred['dynamic'], old ^ d['edit_dynamic'])
    bounds = {key: measure(y, old ^ mask).tolist() for key, mask in {
        'first_if_all_its_errors_corrected': a['could_fix'], 'first_if_harms_rejected': a['no_harm_oracle'],
        'both_if_harms_rejected': a['no_harm_oracle'] | b['no_harm_oracle'],
        'dynamic_if_harms_rejected': a['no_harm_oracle'] | (b['no_harm_oracle'] & go[:, None])}.items()}
    contrasts = {k+'_vs_'+r: paired(y, pred[r], pred[k], all_rows, src, reps) for k, r in
                 [('dynamic', 'equal_count_pre'), ('one_decisive', 'initial'), ('one_pre_supported', 'initial')]}
    return dict(archive=meta['data'], smoke=meta['smoke'], n=n, first=first, second=second,
                routes=routes, changed_stop=int((go ^ same_count).sum()), oracle_only=bounds,
                comparisons=contrasts, scores={k: measure(y, v).tolist() for k, v in pred.items()},
                scope='Diagnostic only. Equal-count ranking fixes the number of eligible second reads, not their '
                      'addresses. Both arms use feedback-selected addresses and the common feasibility set. '
                      'Decisive: post crosses the pre-read price. Not a separately trained policy. '
                      'Oracle bounds are confined to observed binary edits, not retrained policies.')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('path', type=Path)
    args = p.parse_args()
    report = analyze(args.path, 5000)
    with args.path.with_name(args.path.stem+'_funnel.json').open('x', encoding='utf8') as out:
        json.dump(report, out, allow_nan=False, indent=2)
    for tag, s in report['scores'].items():
        print(tag, np.round(s, 6))
