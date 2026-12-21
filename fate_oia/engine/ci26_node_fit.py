"""Fit one conditional score per task node. No test inputs or token files."""
import numpy as np
from pathlib import Path

from fate_oia.engine.ci26_anchor import fit_offsets, sigmoid


def partition(names,split,assignment):
    roles = ('proposal','approval','route','C')
    src = [Path(n).stem.split('_')[0] for n in names]
    if len(set(names))!=len(names):
        raise ValueError('Duplicate training image')
    used = set()
    for role in roles:
        if not set(assignment[role]) <= {names[i] for i in split[role]}:
            raise ValueError('Reader assignment changed')
        used.update(Path(n).stem.split('_')[0] for n in assignment[role])
    result = {k:[i for i in split[k] if src[i] not in used] for k in roles[:3]}
    seen = set(used)
    for k,ids in result.items():
        sources = {src[i] for i in ids}
        if not ids or len(set(ids))!=len(ids) or sources & seen:
            raise ValueError('Need disjoint, unused sources for '+k)
        seen.update(sources)
    return result


def residualize(c,v,m):
    w = .2+np.exp(-abs(m))
    gram = np.einsum('nld,nle->lde',c,c*w[...,None],optimize=True)
    target = np.einsum('nld,nl->ld',c,w*v,optimize=True)
    penalty = np.eye(c.shape[-1])*1.e-3
    penalty[0,0] = 0.
    theta = np.linalg.solve(gram+penalty,target[...,None])[...,0]
    err = v-(theta*c).sum(-1)
    rms = np.sqrt((w*err**2).sum(0)/w.sum(0)).clip(1.e-4)
    return theta,rms


def normalize(c,v,theta,rms):
    return np.clip((v-(c*theta).sum(-1))/rms,-4.,4.)


def fit_scale(c,v,m,y):
    theta,rms = residualize(c,v,m)
    r = normalize(c,v,theta,rms)
    a,b = fit_offsets(m,y)
    base = a+b*m.clip(-10.,10.)
    w = .2+np.exp(-abs(m))
    # The training likelihood has its own intercept. It is not a deployed intercept.
    # Only the nonnegative coefficient of the new direction may change a decision.
    g = np.zeros_like(a)
    for _ in range(15):
        pred = sigmoid(base+r*g)
        grad = (w*r*(pred-y)).sum(0)+16.*g
        h = (w*r*r*pred*(1.-pred)).sum(0)+16.
        g = np.maximum(0.,g-grad/h)
    scale = g/np.maximum(b,.5)
    return theta,rms,a,b,scale


def learn(c,v,m,y,fold,min_support=3):
    if (c.ndim!=3 or c.shape[:2]!=v.shape or v.shape!=y.shape or y.shape!=m.shape or fold.shape!=(len(y),) or
            min_support<1 or
            not np.array_equal(np.unique(fold),np.arange(5)) or not np.isin(y,[0,1]).all() or
            not all(np.isfinite(x).all() for x in (c,v,m,y))):
        raise ValueError('Invalid node calibration data')
    c = np.concatenate((np.ones_like(c[...,:1]),c),-1).astype(float)
    v,m,y = [x.astype(float) for x in (v,m,y)]
    gains,repairs,support = [],[],[]
    for k in range(5):
        fit = fold!=k
        test = ~fit
        theta,rms,a,b,scale = fit_scale(c[fit],v[fit],m[fit],y[fit])
        r = normalize(c[test],v[test],theta,rms)
        z = a+b*m[test].clip(-10.,10.)
        delta = np.clip(r*scale,-1.5,1.5)
        u = z+b*delta
        diff = np.logaddexp(0,z)-np.logaddexp(0,u)+y[test]*(u-z)
        near = abs(m[test])<=1.5
        support.append(np.stack([(near&(y[test]==label)).sum(0) for label in (0,1)]))
        gains.append((diff*near).sum(0)/np.maximum(near.sum(0),1))
        before,after = m[test]>=0,m[test]+delta>=0
        repairs.append(np.stack([((before!=after)&(after==y[test])).sum(0),
                                 ((before!=after)&(after!=y[test])).sum(0)]))
    gains = np.stack(gains)
    support = np.stack(support)
    supported = (support.sum(0)>=min_support).all(0)&((support>0).sum(0)>=2).all(0)
    gate = (gains.mean(0)>0)&((gains>0).sum(0)>=3)&supported
    theta,rms,a,b,scale = fit_scale(c,v,m,y)
    return dict(context=theta,rms=rms,scale=scale,gate=gate),dict(
        support=support.sum(0).tolist(),supported=supported.tolist(),
        gains=gains.tolist(),positive_folds=(gains>0).sum(0).tolist(),enabled=gate.tolist(),
        scale=scale.tolist(),slope=b.tolist(),fold_repairs_before_gate=np.stack(repairs).sum(0).tolist())
