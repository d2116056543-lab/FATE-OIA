"""Does the observation sort errors after matching the pre-read risk?"""
import argparse
import json
from pathlib import Path

import numpy as np

from ci26_outcome_check import digest, read


def pairs(ids, sources, label, side, prior, width=.025):
    # Greedy pairs use no outcomes. Each source is used at most once in this task.
    if len(ids) != len(set(ids)) or not np.isfinite(prior[ids]).all():
        raise ValueError('Unusable matching pool')
    order = ids[np.lexsort((ids, prior[ids], side[ids], label[ids]))]
    left, right, used = [], [], set()
    for pos, i in enumerate(order):
        if sources[i] in used:
            continue
        for j in order[pos+1:]:
            if label[j] != label[i] or side[j] != side[i] or prior[j]-prior[i] > width:
                break
            if sources[i] != sources[j] and sources[j] not in used:
                left.append(i)
                right.append(j)
                used.update([sources[i], sources[j]])
                break
    return np.array(left, int), np.array(right, int)


def compare(y, old, src, labels, prior, posterior, change, valid):
    rows = np.arange(len(labels))
    idx = (rows, labels)
    need = y[idx] != old[idx]
    i, j = pairs(rows[valid], src, labels, old[idx], prior)
    keep = need[i] != need[j]
    x, z = i[keep], j[keep]
    sign = np.where(need[x], 1., -1.)
    out = dict(total=int(valid.sum()), pairs=len(i), informative=len(x),
               mean_pre_gap=float(np.abs(prior[i]-prior[j]).mean()) if len(i) else None)
    for key, v in [('prior', prior), ('posterior', posterior), ('increment', change)]:
        score = (v[x]-v[z])*sign
        out[key] = dict(win=int((score>0).sum()), tie=int((score==0).sum()),
                        rate=float(((score>0)+.5*(score==0)).mean()) if len(score) else None)
    loss = (need-prior)**2-(need-posterior)**2
    out['mean_brier_reduction'] = float(loss[valid].mean()) if valid.any() else None
    out['by_label'] = {}
    for k in np.unique(labels[valid]):
        mask = (labels == k) & valid
        out['by_label'][str(k)] = dict(n=int(mask.sum()), errors=int(need[mask].sum()),
            mean_brier_reduction=float(loss[mask].mean()))
    return out


def audit(path):
    check = json.loads(path.with_name(path.stem+'_verified.json').read_bytes())
    if check['archive'] != digest(path.with_suffix('.npz')):
        raise ValueError('Unverified table')
    _, base = read(path.parent/'ci26_joint12b_base_avg04_08')
    with np.load(path.with_suffix('.npz'), allow_pickle=False) as packed:
        data = dict(packed)
    n = check['n']
    np.testing.assert_array_equal(data['names'], base['names'][:n])
    src = np.array([Path(x).stem.split('_')[0] for x in data['names']])
    result = dict(archive=check['archive'], n=n, smoke=check['smoke'],
        scope='Source-unique pairs within task, turn, label and decision side. Pre-need gap <= .025. '
              'Pairing uses no outcomes. Rate only on discordant pairs, not F1 or a causal effect.')
    for head, key in [('first', 'a'), ('second', 'b')]:
        for t, name in enumerate(('action', 'reason')):
            pre, post, d, cost = [data[head+'_'+k][:, t] for k in ('pre_need', 'post_need', 'change', 'price')]
            mask = (cost > 0) & (True if key == 'a' else data['eligible'])
            if not np.isfinite(d[mask]).all() or ((post[mask]-pre[mask])*d[mask] < 0).any():
                raise ValueError('Invalid gain direction')
            stats = compare(base['y'][:n], base['b'][:n], src, data[key+'_labels'][:, t], pre, post, d, mask)
            result[head+'_'+name] = stats
            print(head, name, stats['informative'], stats['increment'], stats['mean_brier_reduction'])
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('trial', type=Path)
    args = p.parse_args()
    result = audit(args.trial)
    with args.trial.with_name(args.trial.stem+'_signal.json').open('x', encoding='utf8') as out:
        json.dump(result, out, allow_nan=False, indent=2)
