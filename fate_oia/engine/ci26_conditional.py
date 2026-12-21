"""Source-held-out, training-only test of what a single writer actually adds."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from fate_oia.engine.ci26_anchor import sigmoid, source_folds


def predict_folds(x,y,fold):
    # Fit the same small ridge-logistic probe in every arm, with no test scores or cuts.
    if len(x)!=len(y) or len(y)!=len(fold) or len(np.unique(fold))!=5:
        raise ValueError('Incomplete probe split')
    out = np.zeros(len(x))
    for k in np.unique(fold):
        fit = fold!=k
        a = x.astype(float)-x[fit].mean(axis=0,dtype=float)
        a = np.clip(a/np.maximum(a[fit].std(0),.001),-5.,5.)
        a = np.column_stack((np.ones(len(a)),a))
        b,t = a[fit],y[fit].astype(float)
        weight = np.zeros(b.shape[1])
        penalty = np.full_like(weight,16.)
        penalty[0] = .25
        for _ in range(15):
            p = sigmoid(b@weight)
            grad = b.T@(p-t)+penalty*weight
            curv = (b.T*(p*(1-p)))@b + np.diag(penalty)
            step = np.linalg.solve(curv,grad)
            weight -= step/max(1.,np.max(np.abs(step))/2.)
            if np.max(np.abs(step))<1.e-7:
                break
        out[~fit] = a[~fit]@weight
    return out


def evaluate(m,y,risk,d,fold):
    if (m.shape!=(len(m),25) or risk.shape!=m.shape or y.shape!=m.shape or d.shape!=(*m.shape,4)
            or not all(np.isfinite(x).all() for x in (m,y,risk,d)) or not np.isin(y,[0,1]).all()):
        raise ValueError('Incorrect, incomplete, or nonfinite reader menu')
    pi = np.clip(risk.astype(float),1.e-6,1.-1.e-6)
    state = np.log(pi/(1.-pi))
    near = abs(m)<=1.5
    scores = {}
    for j in range(25):
        own = m[:,j:j+1].clip(-8,8)
        other = np.delete(m,j,axis=1).clip(-5,5)
        context = np.column_stack((own,state[:,j],other))
        arms = dict(own=own,risk=np.column_stack((own,state[:,j])),context=context)
        for op in range(4):
            arms['read_'+str(op)] = np.column_stack((context,d[:,j,op]))
        arms['all_four_oracle_cost'] = np.column_stack((context,d[:,j]))
        for key,x in arms.items():
            z = predict_folds(x,y[:,j],fold)
            scores.setdefault(key,np.zeros_like(m,dtype=float))[:,j] = np.logaddexp(0,z)-z*y[:,j]
    report = {}
    for name,sl in (('action',slice(4)),('reason',slice(4,25))):
        keep = near[:,sl]
        gain = {}
        for key in scores:
            if key=='own':
                continue
            ref = {'risk':'own','context':'risk'}.get(key,'context')
            diff = (scores[ref]-scores[key])[:,sl]
            by_label = (diff*keep).sum(0)/np.maximum(keep.sum(0),1)
            gain[key] = dict(reference=ref,micro=float(diff[keep].mean()),macro=float(by_label.mean()),
                             wins=int((by_label>1.e-10).sum()),labels=by_label.tolist())
        report[name] = dict(bits=int(keep.sum()),gain=gain)
    return report


def inspect(root):
    roles = json.loads((root/'reader_split.json').read_bytes())['names']
    sources = lambda names:{Path(v).stem.split('_')[0] for v in names}
    if sources(roles['route']) & sources(roles['approval']+roles['proposal']):
        raise ValueError('Reader fit/evaluation source overlap')
    ids = np.arange(100)
    batches,names = [],[]
    for path in sorted((root/'exposure/read1_warm').glob('01_*.npz')):
        if int(path.stem.split('_')[-1])!=len(names):
            raise ValueError('Missing batch')
        with np.load(path,allow_pickle=False) as z:
            if not ((z['index']==ids).all() and z['legal'].all() and z['permission'][:,ids,ids//4].all()):
                raise ValueError('Wrong instruction layout')
            d = z['proposal'][:,ids,ids//4].reshape(-1,25,4)
            batches.append((z['margin'],z['truth'],z['risk'],d))
            names.extend(z['names'].tolist())
    if sorted(names)!=sorted(roles['route']) or len(set(names))!=len(names):
        raise ValueError('Mismatched route membership')
    fold = source_folds(names)
    report = evaluate(*(np.concatenate(a) for a in zip(*batches)),fold)
    report.update(rows=len(names),folds=np.bincount(fold).tolist(),
                  identity=json.loads((root/'manifest.json').read_bytes())['identity'],
                  scope='Cross-fitted BCE reduction inside beta; all four is a diagnostic, not a legal single read. '
                        'Frozen base saw training images; no test labels or deployment change.')
    return report


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('dest',type=Path)
    args = parser.parse_args()
    if args.root.resolve() in args.dest.resolve().parents or args.dest.exists():
        raise ValueError('Use new paths outside the run')
    with threadpool_limits(limits=1):
        report = inspect(args.root)
    with args.dest.open('x',encoding='utf8') as fp:
        json.dump(report,fp,allow_nan=False,indent=2)
    for task in ('action','reason'):
        print(task,{k:round(v['micro'],6) for k,v in report[task]['gain'].items()},flush=True)
