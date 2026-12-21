"""Fit label-wise training offsets from disjoint source folds, never from the test split."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def source_folds(names, n=5):
    ids = [Path(str(f)).stem.split('_')[0] for f in names]
    return np.array([int(hashlib.sha256(('ci26-offset:'+k).encode()).hexdigest()[:12],16)%n for k in ids])


def sigmoid(z):
    return 1./(1.+np.exp(-np.clip(z,-40.,40.)))


def fit_offsets(margins, targets):
    # Weighted logistic regression on each score relative to its *fixed* deployment cut.
    # Penalize extreme slopes in rare classes, with no permission to reverse score order.
    x = np.clip(margins,-10.,10.).astype(np.float64)
    y = np.asarray(targets,dtype=np.float64)
    if x.shape!=y.shape or x.ndim!=2 or not len(x) or not np.isfinite(x).all():
        raise ValueError('Expected finite, aligned training logits and targets')
    if not ((y==0)|(y==1)).all():
        raise ValueError('Non-binary label')
    weight = .2+np.exp(-np.abs(x))
    mean = ((y*weight).sum(0)+.5)/(weight.sum(0)+1.)
    a,b = np.log(mean/(1-mean)),np.zeros_like(mean)
    def objective(i,j):
        z = i+j*x
        return ((np.logaddexp(0,z)-y*z)*weight).sum(0)+.25*i*i+.5*(j-1)**2
    for _ in range(24):
        prob = sigmoid(a+b*x)
        g = (prob-y)*weight
        h = prob*(1-prob)*weight
        u,v = g.sum(0)+.5*a,(g*x).sum(0)+b-1.
        r,s,t = h.sum(0)+.5,(h*x).sum(0),(h*x*x).sum(0)+1.
        det = r*t-s*s
        da,db = (u*t-v*s)/det,(v*r-u*s)/det
        db = np.minimum(db,b)
        da = (u-s*db)/r
        old = objective(a,b)
        for _ in range(18):
            bad = objective(a-da,b-db)>old+1.e-9
            if not bad.any():
                break
            da[bad] *= .5
            db[bad] *= .5
        a,b = a-da,b-db
        if np.maximum(np.abs(da),np.abs(db)).max()<1.e-7:
            break
    return np.stack((a,b))


def cross_fit(margins, targets, names, n=5):
    if len(names)!=len(margins) or len(set(names))!=len(names):
        raise ValueError('Repeated or missing image')
    fold = source_folds(names,n)
    if n<2 or len(np.unique(fold))!=n:
        raise ValueError('Insufficient source groups for cross-fitting')
    params = np.stack([fit_offsets(margins[fold!=i],targets[fold!=i]) for i in range(n)])
    logits = params[fold,0]+params[fold,1]*margins.clip(-10,10)
    return logits,params,fold


def collect(root,step=1):
    groups = json.loads((root/'reader_split.json').read_bytes())['names']
    tag = 'read%d_predict'%step
    rows = []
    for f in sorted((root/'exposure'/tag).glob('01_*.npz')):
        with np.load(f,allow_pickle=False) as z:
            rows.append((z['names'],z['margin'],z['truth']))
    if not rows:
        raise ValueError('No predictor observations')
    names,margins,targets = [np.concatenate(col) for col in zip(*rows)]
    if len(set(names))!=len(names) or set(names)!=set(groups['proposal']):
        raise ValueError('Unexpected proposal rows')
    return names,margins.astype(float),targets.astype(float)


def score_slice(margins,y,p,q,sl,radius):
    mask = np.abs(margins[:,sl])<=radius
    if not mask.any():
        return dict(bits=0)
    truth = y[:,sl][mask]
    out = dict(bits=len(truth),observed=float(truth.mean()))
    for key,r in [('raw',p),('oof',q)]:
        pred = r[:,sl][mask]
        err = pred-truth
        count = mask.sum(0)
        by_class = ((r[:,sl]-y[:,sl])*mask).sum(0)/np.maximum(count,1)
        out[key] = dict(mean=float(pred.mean()),brier=float(np.mean(err**2)),
                        mean_logit_gradient=float(err.mean()),
                        macro_abs_gradient=float(np.abs(by_class[count>0]).mean()))
    return out


def report(root,source):
    from fate_oia.engine.ci26_base import load,file_sha256
    manifest = json.loads((root/'manifest.json').read_bytes())
    base = source/'best_base.pth'
    if file_sha256(base)!=manifest['reader_reference']['base_sha']:
        raise ValueError('Wrong baseline')
    dep = load(base)['dep']
    if dep['hash']!=manifest['reader_reference']['decoder']:
        raise ValueError('Wrong threshold source')
    tau = dep['tau'].numpy()
    names,m,y = collect(root)
    q,params,fold = cross_fit(m,y,names)
    raw = sigmoid(m+np.log(tau/(1.-tau)))
    out = dict(identity=manifest['identity'],rows=len(y),fold_counts=np.bincount(fold).tolist(),
               scope='proposal training rows; main model saw all; no test input or threshold change',
               median_parameters=np.median(params,axis=0).tolist())
    for k,sl in [('action',slice(4)),('reason',slice(4,25))]:
        out[k] = {str(r):score_slice(m,y,raw,sigmoid(q),sl,r) for r in (.1,.35,1.5)}
    return out


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for k in ('root','source','dest'):
        parser.add_argument(k,type=Path)
    args = parser.parse_args()
    if any(r.resolve() in args.dest.resolve().parents for r in (args.root,args.source)):
        raise ValueError('Keep report outside both runs')
    stats = report(args.root,args.source)
    with args.dest.open('x',encoding='utf8') as fp:
        json.dump(stats,fp,indent=2,allow_nan=False)
    print('OOF',stats['fold_counts'],stats['reason']['0.35'],flush=True)
