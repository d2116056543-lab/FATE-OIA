"""Read-only v8 failure attribution. Gold is used only after all paths are fixed."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import torch

from fate_oia.engine.ci26_base import atomic, file_sha256, loader, replay, truth
from fate_oia.engine.ci26_bench import setup
from fate_oia.engine.ci26_deploy import metrics, views, NAMES
from fate_oia.engine.ci26_infer import restore
from fate_oia.models.ci26_policy import start, take


def counts(mask):
    return [int(mask[..., :4].sum()), int(mask[..., 4:].sum())]


def candidate_counts(changes, legal, pred, y):
    eligible = changes & legal[..., None]
    errors = pred != y
    distinct = eligible.any(1)
    def pairs(mask):
        return int((mask[..., :4].any(-1) & mask[..., 4:].any(-1)).sum())
    return dict(events=counts(eligible), correctable_events=counts(eligible & errors[:, None]),
                distinct_wrong=counts(distinct & errors), distinct_correct=counts(distinct & ~errors),
                paired_candidate=pairs(eligible), paired_both_correctable=pairs(eligible & errors[:, None]))


@torch.no_grad()
def replay_batch(model, policy, dep, batch):
    s = views(model, batch, dep, True)
    ref, tau = dep['ref'], dep['tau']
    end, path = policy(s, ref)
    state = start(s)
    menu = policy.menu(s, state, 0)
    price = policy.price(s, state, 0, menu, ref)
    b = s['p0'] >= tau
    legal = menu['legal']
    first = path[0]
    chosen = first['ins']['index']
    on = first['obs']['active']
    risk = price['p'][:, 0]
    near = ((state['z'] - torch.logit(tau)).abs() <= 1.50001) & (s['p0'] > 0) & (s['p0'] < 1)
    out = dict(orig=s['p0'], live=end['p'], b=b, near=near, risk=risk, legal=legal,
               selected=first['ins']['permission'] & on[..., None], direct=price['direct'],
               one=price['one_gain'], conditional=price['gain'], active=on,
               used_first=first['decision']['approved'], reached=price['reachable'])
    for mode in ('live', 'no_anchor', 'unconditional', 'mean', 'no_content'):
        obs = policy.observe(s, state, 0, menu, legal, mode)
        change = ((state['z'][:, None]+obs['proposal']).sigmoid() >= tau) != b[:, None]
        change &= (obs['proposal'] != 0) & menu['permission']
        d = policy.approve(s, state, 0, menu, obs, ref)
        if mode == 'live':
            out['support_cross'] = change & d['risk_support'][:, None]
            out['selected_cross'] = take(change, chosen) & on[..., None]
            out['max_write_gap'] = (take(obs['proposal'], chosen)*on[..., None]-first['obs']['proposal']).abs().amax((1, 2))
        out[mode+'_cross'] = change
        out[mode+'_allow'] = d['approved']
    return {k: v.cpu() for k, v in out.items()}


def describe(z, tau):
    b, y = z['b'], z['y']
    err, near = b != y, z['near']
    pred_error = (z['risk']-b.float()).abs()
    quality = []
    for sl in (slice(0, 4), slice(4, 25)):
        valid = near[:, sl]
        quality.append(dict(n=int(valid.sum()), true_error=float(err[:, sl][valid].float().mean()),
                            estimated_error=float(pred_error[:, sl][valid].mean())))
    out = dict(n=len(b), near_wrong=counts(near & err), error_risk=quality,
               near_wrong_active=counts(near & err & z['active']),
               selected_near_wrong=counts(near & err & z['selected'][:, 0]),
               max_write_gap=float(z['max_write_gap'].max()))
    for name in ('one', 'conditional'):
        gain = z[name]
        pos = (gain[..., 0] > 0) & (gain[..., 1] >= 0) & z['legal']
        out[name] = dict(action_positive_before_veto=int(pos.any(1).sum()),
                         action_positive_after_veto=int((pos & (gain >= 0).all(2)).any(1).sum()))
    for key, val in z.items():
        if key.endswith(('_cross', '_allow')) or key in ('direct', 'used_first'):
            out[key] = candidate_counts(val, z['legal'] if val.size(1) > 1 else z['active'], b, y)
    for key in ('live', 'orig'):
        score = metrics(y.numpy(), z[key].numpy() >= tau)
        out[key] = {k:score[k] for k in NAMES}
    return out


def run(previous, dest):
    if dest.exists() or previous.resolve() in dest.resolve().parents:
        raise ValueError('Write to a new report outside the source run')
    opt = replay.load_config('configs/vetra_ci26.yaml')
    cfg, train, test, splits, _ = setup(opt)
    model, policy, dep = restore(previous/'deployment.pth')
    manifest = json.loads((previous/'manifest.json').read_bytes())
    report = dict(checkpoint=file_sha256(previous/'deployment.pth'), identity=manifest['identity'])
    with np.load(previous/'test/audit_best.npz', allow_pickle=False) as f:
        names, live, orig, labels, tau = [f[k] for k in ('names','p','orig','y','tau')]
    for group, ds, ids in (('train_route', train, splits['route']), ('test', test, list(range(len(test))))):
        rows, seen = [], []
        for i, cpu in enumerate(loader(ds, ids, cfg, manifest['batch'], opt['workers'], manifest['seed'])):
            row = replay_batch(model, policy, dep, {'image':cpu['image'].cuda()})
            row['y'] = truth(cpu).bool()
            seen.extend(cpu['file_name'])
            rows.append(row)
            if (i+1) % 50 == 0:
                print('PROBE', group, len(seen), flush=True)
        z = {k:torch.cat([v[k] for v in rows]) for k in rows[0]}
        if seen != [ds.samples[i].file_name for i in ids] or len(set(seen)) != len(ids):
            raise AssertionError('Invalid image coverage')
        if group == 'test':
            checks = [np.array_equal(v, z[k].numpy()) for v,k in ((orig,'orig'), (live,'live'), (labels,'y'))]
            if not all(checks) or names.tolist() != seen or not np.array_equal(dep['tau'].cpu().numpy(), tau):
                raise AssertionError('Not an exact v8 replay')
            report['verified_replay'] = True
        report[group] = describe(z, tau)
        print('RESULT',group,json.dumps(report[group]), flush=True)
        del rows, z
    atomic(dest, report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('previous', type=Path)
    parser.add_argument('dest', type=Path)
    args = parser.parse_args()
    run(args.previous, args.dest)
