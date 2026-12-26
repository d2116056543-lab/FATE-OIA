"""Soft local joint constraints: project same-image predicate forecasts, no learned pilot slope."""
import argparse
import json
from pathlib import Path
import numpy as np
from ci30_predicate import signed_readout, sigmoid, logit
import ci33_conditional as cond
import ci30_audit as audit
from ci33_transport import coverage,subsets

SETS=((0,4,5,6),(1,7,8,9,10,11,12),(2,13,14,15,19,20,21),(3,16,17,18,22,23,24))


def population(data,split):
    root=data/'ci28_scores01'; files=json.loads((root/'COMPLETE.json').read_bytes())['files']
    names=[];targets=[]
    for arm in ['oof0','oof1','oof2','oof3','outer']:
        path=root/(arm+'.npz');audit.require(audit.sha(path)==files[arm],'Changed labels')
        # Only names and binary training labels; no scores from other models.
        with np.load(path,allow_pickle=False) as f:
            names.extend(f['names'].tolist());targets.append(f['y'].astype(bool))
    y=np.concatenate(targets);train=json.loads((data/'ci27_scan01/data.json').read_bytes())['names']
    audit.require(len(names)==len(set(names))==16082 and set(names)==set(train),'Training membership')
    if split=='outer':
        excluded=set(cond.load(data,'cal')[3])|set(cond.load(data,'outer')[3])
        keep=np.array([Path(n).stem.split('_')[0] not in excluded for n in names])
        y=y[keep];audit.require(len(y)==11646,'Fit only')
    return y


def grammar(y,control=False):
    groups=[]
    for group in SETS:
        ids=list(group);n=len(ids);slots=np.arange(1<<n)[:,None]>>np.arange(n)&1
        bits=y[:,ids].copy()
        if control and ids[0]>=2:
            bits[:,1:]=y[:,np.asarray(ids[1:])+(3 if ids[0]==2 else -3)]
        counts=np.bincount(bits@(1<<np.arange(n)),minlength=len(slots)).astype(float)
        # A product-of-marginals pseudocount keeps even unobserved states possible.
        u=(bits.sum(0)+1)/(len(bits)+2)
        prob=(counts+16.*np.prod(np.where(slots,u,1.-u),1))/(len(y)+16.)
        groups.append(dict(ids=ids,prior=prob.tolist()))
    return groups


def moments(prob,tgt,anchor,steps=20):
    # Solve min KL(Q||P) + sum_j w_j KL(E_Q[bit_j] || p_j) using coordinate descent.
    # Each single-bit exponential tilt changes its marginal log odds by exactly the tilt.
    n=tgt.shape[1]; states=(np.arange(len(prob))[:,None]>>np.arange(n))&1
    prior=np.array(prob);q=np.broadcast_to(prior,(len(tgt),len(prob))).copy()
    eta=np.zeros_like(tgt);weight=np.full(n,3.);weight[0]=anchor
    for _ in range(steps):
        for j in range(n):
            hit=states[:,j].astype(bool)
            margin=logit(q[:,hit].sum(1).clip(1.e-12,1.-1.e-12))
            step=(weight[j]*(tgt[:,j]-margin)-eta[:,j])/(weight[j]+1.)
            eta[:,j]+=step
            q[:,hit]*=np.exp(step[:,None]);q/=q.sum(1,keepdims=True)
    marginal=logit((q@states).clip(1.e-12,1.-1.e-12))
    return marginal,np.abs(eta+weight*(marginal-tgt)).max()


def project(base,groups):
    z=base.copy();residual=[]
    for rec in groups:
        js=rec['ids'];values=base[:,js].clip(-12.,12.)
        # More confidence in action on the side axes, where the reason vocabulary is incomplete.
        out,err=moments(rec['prior'],values,8. if js[0]>=2 else 5.)
        z[:,js]+=out-values;residual.append(float(err))
    return z,residual


def predict(x,m,groups):
    raw=signed_readout(x['z'],x['flip'],m['edges'],m['prior'],mode='mirror_only')
    base=signed_readout(x['z'],x['flip'],m['edges'],m['prior'])
    # Do not accumulate a second copy of the prior message: compare with the old path directly.
    mapped,err=project(raw,groups)
    return base,mapped,err


def run(data,root,dev):
    split='development' if dev else 'outer'; labels=population(data,split)
    real=grammar(labels);wrong=grammar(labels,True)
    root.mkdir(exist_ok=True,parents=True);audit.save(root/'prior.json',dict(n=len(labels),real=real,opposite=wrong))
    x,m,y,g,n=cond.load(data,split);tau=np.asarray(m['tau'])
    np.testing.assert_allclose((labels.sum(0)+1)/(len(labels)+2),m['prior'],atol=5.e-8,rtol=0)
    base,z,err=predict(x,m,real);opp=predict(x,m,wrong)[1]
    mini=predict({k:v[:1] for k,v in x.items()},m,real)[1]
    np.testing.assert_allclose(z[:1],mini,atol=1.e-11,rtol=0.)
    rows=dict(baseline=base,projected=z,opposite=opp,act_only=np.c_[z[:,:4],base[:,4:]],
              reason_only=np.c_[base[:,:4],z[:,4:]],long=np.c_[z[:,:2],base[:,2:4],z[:,4:13],base[:,13:]],
              lateral=np.c_[base[:,:2],z[:,2:4],base[:,4:13],z[:,13:]])
    print('KKT residual',err,flush=True)
    scores=cond.table(rows,cond.observe(x,m),y,g,tau,2000)
    extra=subsets(rows,y,g,tau,coverage(data,n,g)) if dev else {}
    audit.save(root/'report.json',dict(primary='projected',mode=split,scores=scores,subsets=extra,
               script=audit.sha(Path(__file__)),prior=audit.sha(root/'prior.json'),n=len(y),fit=len(labels),
               residual=err,independent_test=False))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--dev',action='store_true');run(**vars(ap.parse_args()))
