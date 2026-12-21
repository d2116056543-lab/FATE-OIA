"""Optimistic macro-F1 ceilings from per-label confusion counts. No deployable rule."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def confusion(row):
    x = np.array([row[k] for k in ('TP','FP','FN')])
    if x.shape!=(3,25) or x.dtype.kind not in 'iu' or (x<0).any():
        raise ValueError('Need 25 valid confusion counts')
    return x.astype(np.int64)


def edits(base,observed):
    a,b = confusion(base),confusion(observed)
    if (not np.array_equal(a[0]+a[2],b[0]+b[2]) or base['n']!=observed['n'] or
            any(base[k]!=observed[k] for k in ('calibration','order_hash'))):
        raise ValueError('Baseline or evaluation order changed')
    dt,df = (b-a)[:2]
    corrected,harmed = (np.asarray(observed[k]) for k in ('corrected','harmed'))
    if not np.array_equal(corrected-harmed,dt-df):
        raise ValueError('Edits do not reconcile')
    # Aggregate TP/FP deltas alone do not identify which edits were additions.
    # A paired archive is required for a direction-aware ceiling.
    return corrected,harmed


def ceiling(c,adds,dels):
    tp,fp,fn = c
    if (adds>fn).any() or (dels>fp).any() or (adds<0).any() or (dels<0).any():
        raise ValueError('More repairs than errors')
    p = tp+adds
    d = 2*tp+fn+fp+adds-dels
    return dict(macro=float(np.mean(2*p/np.maximum(1,d))),overall=float(2*p.sum()/max(1,d.sum())),
                correct_adds=int(adds.sum()),correct_removals=int(dels.sum()))


def minimum(c,target,cap=2048):
    # At a fixed number of edits, a repaired FN is at least as useful as a repaired
    # FP. For a single class, spend the FN budget first, then solve over classes.
    best = np.full(cap+1,-np.inf)
    best[0] = 0.
    for tp,fp,fn in c.T:
        k = np.arange(min(cap,fn+fp)+1)
        a = np.minimum(k,fn)
        gains = 2*(tp+a)/np.maximum(1,2*tp+fp+fn+2*a-k)
        nxt = np.full_like(best,-np.inf)
        for i,v in enumerate(gains):
            np.maximum(nxt[i:],best[:cap+1-i]+v,out=nxt[i:])
        best = nxt
    ok = np.flatnonzero(best>=target*c.shape[1]-1.e-12)
    return int(ok[0]) if len(ok) else None


def summarize(base,stages):
    c = confusion(base)
    out = {}
    for name,sl,target in [('action',slice(4),.75),('reason',slice(4,25),.42)]:
        current = c[:,sl]
        rows = {}
        for step,m in stages.items():
            a,b = (np.asarray(m[k])[sl] for k in ('add_right','del_right'))
            rows[step] = ceiling(current,a,b)
        out[name] = dict(target=target,min_perfect_bit_edits=minimum(current,target),stages=rows)
    return dict(**out,scope='Truth-only optimistic analysis. No model fitting. Minimum ignores oF1, '
                'cost, authorization, conflicts and harms. Menu bounds allow incompatible choices per label; '
                'observed bounds discard only harms at the executed endpoint, not alternative paths.')


def archive(path,base):
    with np.load(path,allow_pickle=False) as z:
        y = z['y'].astype(bool)
        orig = z['orig']>=z['tau']
        pred = z['p']>=z['tau']
        names = z['names'].tolist()
        if (len(names)!=base['n'] or len(set(names))!=len(names) or
                hashlib.sha256(json.dumps(names,sort_keys=True).encode()).hexdigest()!=base['order_hash'] or
                not np.isfinite(z['p']).all() or not np.isfinite(z['orig']).all()):
            raise ValueError('Changed inputs or order')
        if not np.array_equal(np.array([(y&orig).sum(0),(~y&orig).sum(0),(y&~orig).sum(0)]),confusion(base)):
            raise ValueError('Mismatched reference')
        metrics = json.loads(path.with_suffix('.json').read_bytes())
        corrected,harmed = edits(base,metrics)
        if (not np.array_equal(corrected,((orig!=pred)&(pred==y)).sum(0)) or
                not np.array_equal(harmed,((orig!=pred)&(pred!=y)).sum(0))):
            raise ValueError('Endpoint does not match its metric table')
        return dict(add_right=(~orig&pred&y).sum(0),del_right=(orig&~pred&~y).sum(0))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for name in ('base','inputs','dest'):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    base = json.loads(args.base.read_bytes())
    if args.inputs.suffix=='.npz':
        stages = {'observed':archive(args.inputs,base)}
    else:
        report = json.loads(args.inputs.read_bytes())
        if report['rows']!=base['n'] or report['source']['decoder']!=base['calibration']:
            raise ValueError('Incompatible paired analysis')
        stages = {k:v['per_label'] for k,v in report['directional_funnel']['steps'].items()}
    result = summarize(base,stages)
    with args.dest.open('x',encoding='utf8') as f:
        json.dump(result,f,indent=2,allow_nan=False)
    for task in ('action','reason'):
        r = result[task]
        print(task,r['min_perfect_bit_edits'],{k:round(v['macro'],6) for k,v in r['stages'].items()})
