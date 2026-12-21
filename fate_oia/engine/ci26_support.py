"""Separate pre-grant support, executed effects, and full-field sensitivity."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def logloss(y, p):
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError('Invalid probabilities')
    return -np.log(np.where(y, p, 1. - p).clip(1.e-12))


def interval(x, groups, reps=5000, seed=24251):
    # Each draw resamples whole source groups. The estimand is the per-image mean.
    ids, inv = np.unique(groups, return_inverse=True)
    inv = inv.reshape(-1)
    sums = np.zeros((len(ids), x.shape[1]+1))
    np.add.at(sums, inv, np.column_stack((x, np.ones(len(x)))))
    rng = np.random.default_rng(seed)
    draws = []
    for i in range(0, reps, 64):
        idx = rng.integers(len(ids), size=(min(64, reps-i), len(ids)))
        selected = sums[idx].sum(1)
        draws.append(selected[:, :-1]/selected[:, -1:])
    return np.quantile(np.concatenate(draws), [.0125, .9875], axis=0)


def compare(y, tau, base, actual, control, groups, reps=5000):
    if (y.ndim != 2 or not len(y) or y.shape[1] != 2 or len(groups) != len(y) or
            any(v.shape != y.shape for v in (tau, base, actual, control)) or
            not np.isin(y, [0, 1]).all() or not ((tau > 0) & (tau < 1)).all()):
        raise ValueError('Need paired action and reason rows')
    y = y.astype(bool)
    base_loss, loss, other = [logloss(y, p) for p in (base, actual, control)]
    effect = other-loss
    support = (effect > 1.e-6) & (base_loss-loss > 1.e-6)
    changed = (actual >= tau) != (base >= tau)
    correct = (actual >= tau) == y
    both = support.all(1)
    return dict(n=len(y), sources=len(set(groups)), mean_bce_advantage=effect.mean(0).tolist(),
                interval975=interval(effect, groups, reps).tolist(),
                mean_bce_drop_vs_base=(base_loss-loss).mean(0).tolist(),
                better=(effect > 1.e-6).sum(0).tolist(), worse=(effect < -1.e-6).sum(0).tolist(),
                both_support=int(both.sum()), both_support_by_edits=np.bincount(
                    changed[both].sum(1), minlength=3).tolist(),
                both_support_and_correct=int((both & correct.all(1)).sum()),
                corrected=(changed & correct).sum(0).tolist(), harmed=(changed & ~correct).sum(0).tolist())


def audit(archive, receipt):
    meta = json.loads(receipt.read_bytes())
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != meta['archive']:
        raise ValueError('Unverified intervention archive')
    with np.load(archive, allow_pickle=False) as z:
        eligible = z['pair_eligible']
        labels = z['labels'][eligible]
        if (len(eligible) != 4572 or eligible.sum() != meta['results']['planned']['n'] or
                not ((labels[:, 0] >= 0) & (labels[:, 0] < 4) &
                     (labels[:, 1] >= 4) & (labels[:, 1] < 25)).all() or
                not np.array_equal(z['p'], z['arm_live']) or not np.array_equal(z['orig'], z['arm_zero'])):
            raise ValueError('Eligibility or endpoint drift')
        groups = [Path(n).stem.split('_')[0] for n in z['names'][eligible]]
        def pick(k):
            return np.take_along_axis(z[k][eligible], labels, axis=1).astype(float)
        y, tau, base, live = pick('y'), z['tau'][labels], pick('orig'), pick('arm_live')
        margin = np.log(base) - np.log1p(-base)
        def proposal(key):
            return 1./(1.+np.exp(-margin-z['pair_'+key][eligible]))
        def assess(x, c):
            return compare(y, tau, base, x, c, groups)
        out = dict(proposal=assess(proposal('actual'), proposal('control')),
                   executed=assess(live, pick('arm_wrong_content')),
                   fixed_first_removal=assess(live, pick('arm_fixed_replacement')),
                   rerouted_removal=assess(live, pick('arm_rerouted_replacement')))
        if not np.array_equal(z['cost_live'][eligible], z['cost_wrong_content'][eligible]):
            raise ValueError('Executed comparison changed read budget')
        # Negative controls remove another region, so compare their *losses* with real removal.
        for label, a, b in [('branch', 'rerouted_replacement', 'matched'),
                            ('whole_field', 'full_remove', 'full_matched')]:
            real, sham = pick('arm_'+a), pick('arm_'+b)
            adv = logloss(y, real)-logloss(y, sham)
            out[label+'_specificity'] = dict(mean_removal_excess=adv.mean(0).tolist(),
                interval975=interval(adv, groups).tolist(), both_excess=int((adv > 1.e-6).all(1).sum()),
                matched_read_counts=int((z['cost_'+a][eligible] == z['cost_'+b][eligible]).sum()))
        for k in ('fixed_replacement', 'rerouted_replacement', 'wrong_content'):
            out['equal_reads_'+k] = int((z['cost_'+k][eligible] == z['cost_live'][eligible]).sum())
    return dict(archive=digest, model=meta['model'], results=out,
                scope='Planned first-read pairs only. Proposal is a nondeployed intervention. '
                      'Support requires lower log loss than both zero read and the named control, '
                      'not two flips. Sensitivity is not proof of object grounding. Feature removal '
                      'can change subsequent purchases; cost is matched for executed wrong content only. '
                      'Internal test diagnostics, not independent inference.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for key in ('archive', 'receipt', 'dest'):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    report = audit(args.archive, args.receipt)
    with args.dest.open('x', encoding='utf8') as f:
        json.dump(report, f, allow_nan=False, indent=2)
    print(json.dumps(report['results'], indent=2))
