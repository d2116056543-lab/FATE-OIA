"""Bound lost two-read opportunities without reading outcome labels."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def analyse(one, long, legal, index, active, commit, fee, priority):
    if (one.shape != long.shape or one.shape != (*legal.shape, 4) or fee < 0 or
            not np.isfinite(one).all() or not np.isfinite(long).all() or not (priority > 0).all()):
        raise ValueError('Incomplete price table')
    if not np.array_equal(active, commit):
        raise ValueError('This audit requires every purchased first read to be short')
    def valid(g):
        return legal & (g >= 0).all(-1) & (g[..., ::2] > 0).any(-1)
    ok1, ok2 = valid(one), valid(long)
    a, b = (one*priority).sum(-1), (long*priority).sum(-1)
    short = np.where(ok1, a, -np.inf).max(1)
    threshold = np.maximum(short, fee)
    # Per-candidate payment probability was not recorded. Give the second read
    # zero incremental cost for an optimistic bound, not a replay of rank().
    best = np.where(ok2, b, -np.inf).max(1)
    rows = np.arange(len(index))
    if not np.array_equal(active, short > fee):
        raise ValueError('Entry decisions do not match the supplied costs')
    np.testing.assert_allclose(a[rows,index][active], short[active], atol=1.e-6, rtol=1.e-5)
    if (best > threshold + fee + 1.e-6).any():
        raise ValueError('A long route wins even with full cost; check tie logic and config')
    potential = (b > threshold[:,None]) & legal
    idx = (rows,index)
    types = dict(no_feasible_long=~ok2.any(1),
                 feasible_but_no_free_win=ok2.any(1) & (best <= threshold),
                 free_win_only=best > threshold)
    if not (np.stack(list(types.values())).sum(0) == 1).all():
        raise AssertionError('Stop attribution did not partition the rows')
    tests = dict(**types, any_positive_scalar_advantage=potential.any(1),
                 positive_but_blocked_by_axes=potential.any(1) & (best <= threshold),
                 active_same_instruction_feasible=active & ok2[idx],
                 active_same_instruction_better=active & ok2[idx] & (b[idx] > a[idx]))
    for name,sl in [('action',slice(0,2)), ('reason',slice(2,4))]:
        own = long[...,sl]
        good = legal & (own[...,0]>0) & (own[...,1]>=0)
        gain = (own*priority[sl]).sum(-1)
        tests['hypothetical_'+name+'_alone_wins'] = ((gain>threshold[:,None]) & good).any(1)
    return {k:[int(v[active].sum()),int(v[~active].sum())] for k,v in tests.items()}


def audit(root, origin):
    import torch
    cfg = json.loads((origin/'manifest.json').read_bytes())
    pilot = json.loads((root/'RESULT.json').read_bytes())
    ck = origin/'best_base.pth'
    if hashlib.sha256(ck.read_bytes()).hexdigest() != pilot['base']:
        raise ValueError('Mismatched base model')
    dep = torch.load(ck,map_location='cpu',weights_only=False)['dep']
    if dep['hash'] != pilot['score']['calibration']:
        raise ValueError('Mismatched price basis')
    priority = dep['ref']['priority'].numpy()
    fee = cfg['config']['cost_per_read']
    total, n = {}, 0
    with np.load(root/'test/paired_all.npz',allow_pickle=False) as tab:
        names,spent = tab['names'],tab['spent']
    for j,path in enumerate(sorted((root/'audit').glob('events_*.npz'))):
        if path.name != 'events_%04d.npz'%j:
            raise ValueError('Missing audit block')
        with np.load(path,allow_pickle=False) as z:
            span = slice(n,n+len(z['names']))
            np.testing.assert_array_equal(names[span],z['names'])
            np.testing.assert_array_equal(spent[span],z['r0_active'].astype(int))
            fields = ('one_gain','conditional_gain','candidate_legal','index','active','commit_one')
            result = analyse(*(z['r0_'+k] for k in fields),fee,priority)
            for k,v in result.items():
                total[k] = total.get(k,0)+np.asarray(v)
            n = span.stop
    if n != len(names) or n != 4572 or not np.array_equal(np.bincount(spent,minlength=3),pilot['score']['read_hist']):
        raise ValueError('Unexpected test rows')
    return dict(n=n,fee=fee,priority=priority.tolist(),policy=pilot['policy'],
                groups=['first purchased','no purchase'],counts={k:v.tolist() for k,v in total.items()},
                scope='Bounds with zero incremental cost. No new writes, label access or performance claim.')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for k in ('root','origin','dest'):
        p.add_argument(k,type=Path)
    args = p.parse_args()
    if args.dest.resolve().parent != args.root.resolve().parent:
        raise ValueError('Keep output outside the experiment')
    out = audit(args.root,args.origin)
    with args.dest.open('x',encoding='utf8') as fp:
        json.dump(out,fp,allow_nan=False,indent=2)
    print(out)
