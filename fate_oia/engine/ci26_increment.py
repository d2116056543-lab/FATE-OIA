"""On held-out reader sources, separate helpful re-ranking from a common logit shift."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from fate_oia.engine.ci26_anchor import collect, fit_offsets


def conditional_gap(margin, truth, shift, groups, width=.1):
    # Expected difference between the real change in logistic loss and the change
    # after randomly assigning a different source's label in the same margin bin.
    # The log-partition term cancels exactly. Positive means better than reassignment.
    if width<=0 or not (margin.shape==truth.shape==shift.shape==groups.shape):
        raise ValueError('Unaligned conditional comparison')
    cell = np.floor(margin/width).astype(int)
    _,c = np.unique(cell,return_inverse=True)
    _,g = np.unique(np.stack((cell,groups),1),axis=0,return_inverse=True)
    c,g = c.ravel(),g.ravel()
    total = np.bincount(c)[c]-np.bincount(g)[g]
    positives = np.bincount(c,truth)[c]-np.bincount(g,truth)[g]
    # Give the two orders of every pair the same weight even with duplicate sources.
    # Normalize within each bin so a constant shift has identically zero benefit.
    weight = np.bincount(c,total)[c].clip(min=1)/np.bincount(c)[c]
    return (truth*total-positives)*shift/weight, total>0


def diagnostics(m,y,shifts,groups,ref,raw,cut=.35):
    if shifts.shape!=(*m.shape,4) or not (m.shape==y.shape==ref.shape==raw.shape):
        raise ValueError('Unexpected question layout')
    if not all(np.isfinite(x).all() for x in (m,y,shifts,ref,raw)):
        raise ValueError('Nonfinite scores')
    report = {}
    for name,sl in [('action',slice(4)),('reason',slice(4,25))]:
        near = np.abs(m[:,sl])<=cut
        if not near.any():
            raise ValueError('Empty comparison')
        out = {}
        for op in range(5):
            d = shifts[:,:,op] if op<4 else shifts.mean(2)
            delta = d[:,sl][near]
            truth = y[:,sl][near]
            row = dict(bits=len(delta),negative=float((delta<0).mean()),mean=float(delta.mean()))
            for k,base in [('native',raw),('anchor',ref)]:
                z = base[:,sl][near]
                change = np.logaddexp(0,z)-np.logaddexp(0,z+delta)+truth*delta
                row[k+'_bce_gain'] = float(change.mean())
            vals,valid = [],[]
            for j in np.arange(m.shape[1])[sl]:
                keep = np.abs(m[:,j])<=cut
                if not keep.any():
                    continue
                a,b = conditional_gap(m[keep,j],y[keep,j],d[keep,j],groups[keep])
                vals.append(a)
                valid.append(b)
            live = np.concatenate(valid)
            row['paired_bits'] = int(live.sum())
            row['label_gap'] = float(np.concatenate(vals)[live].mean()) if live.any() else None
            out[str(op) if op<4 else 'mean_not_deployment'] = row
        report[name] = out
    return report


def inspect(root,source,role):
    from fate_oia.engine.ci26_base import load, file_sha256, prefix
    manifest = json.loads((root/'manifest.json').read_bytes())
    reference = manifest['reader_reference']
    if file_sha256(source/'best_base.pth')!=reference['base_sha']:
        raise ValueError('Backbone mismatch')
    dep = load(source/'best_base.pth')['dep']
    if dep['hash']!=reference['decoder']:
        raise ValueError('Decoder mismatch')
    tau = dep['tau'].numpy()
    proposed,train_m,train_y = collect(root)
    a,b = fit_offsets(train_m,train_y)
    stage = {'approval':'read1_approval','route':'read1_warm'}[role]
    groups = json.loads((root/'reader_split.json').read_bytes())['names']
    rows = []
    j = np.arange(100)
    for path in sorted((root/'exposure'/stage).glob('01_*.npz')):
        with np.load(path,allow_pickle=False) as z:
            if not (z['index']==j).all() or not z['legal'].all() or not z['permission'][:,j,j//4].all():
                raise ValueError('Incomplete or reordered first menu')
            d = z['proposal'][:,j,j//4].reshape(-1,25,4)
            rows.append((z['names'],z['margin'],z['truth'],d))
    if not rows:
        raise ValueError('No observations')
    names,m,y,h = [np.concatenate(x) for x in zip(*rows)]
    sources = [prefix(x) for x in names]
    if (set(names)!=set(groups[role]) or len(names)!=len(set(names)) or
            set(sources).intersection(prefix(x) for x in proposed)):
        raise ValueError('Missing, duplicated or overlapping source')
    ids = np.unique(sources,return_inverse=True)[1].ravel()
    scores = diagnostics(m.astype(float),y.astype(float),h.astype(float),ids,
                         a+b*m.clip(-10,10),m+np.log(tau/(1.-tau)))
    return dict(role=role,rows=len(names),identity=manifest['identity'],scores=scores,
        scope='Frozen writer; training split disjoint from proposal only. No policy or test score. '
              'Conditional separation includes remaining state, not proof of local visual use.')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for name in ('root','source','dest'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--role',choices=('approval','route'),default='approval')
    args = parser.parse_args()
    if any(p.resolve() in args.dest.resolve().parents for p in (args.root,args.source)):
        raise ValueError('Write the diagnostic outside the run')
    report = inspect(args.root,args.source,args.role)
    with args.dest.open('x',encoding='utf8') as f:
        json.dump(report,f,indent=2,allow_nan=False)
    for task,rows in report['scores'].items():
        print(task,rows['mean_not_deployment'],flush=True)
