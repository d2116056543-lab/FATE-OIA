"""Single-checkpoint longitudinal predicate projection and independent binary replay."""
import argparse
import json
from pathlib import Path
import numpy as np
import ci30_predicate as layer
import ci30_audit as audit
import ci33_conditional as cond
import ci33_moments as joint
from ci33_transport import coverage, subsets


def export(labels, meta):
    audit.require(labels.shape in ((11646,25),(16082,25)) and labels.dtype==bool, 'Training labels only')
    np.testing.assert_allclose((labels.sum(0)+1)/(len(labels)+2),meta['prior'],rtol=0,atol=5.e-8)
    return dict(groups=joint.grammar(labels)[:2],n=len(labels),
                **{k:meta[k] for k in ('edges','tau','prior','parent','reflect','mirror')})


def read(z,flip,spec,mode='joint'):
    audit.require(np.array_equal(spec['reflect'],layer.PI) and spec['mirror']==.25 and
                  [q['ids'] for q in spec['groups']]==[list(j) for j in joint.SETS[:2]] and
                  mode in ('joint','off','independent','no_action','no_pair'),'Protocol mismatch')
    base=layer.signed_readout(z,flip,spec['edges'],spec['prior'])
    if mode=='off': return base
    raw=layer.signed_readout(z,flip,spec['edges'],spec['prior'],mode='mirror_only')
    if mode=='no_pair':
        base[:,4:13]=raw[:,4:13]
        return base
    for rec in spec['groups']:
        ids=rec['ids']; n=len(ids); prob=np.array(rec['prior'])
        audit.require(prob.shape==(1<<n,) and (prob>0).all() and abs(prob.sum()-1)<1.e-9,'Invalid state prior')
        if mode in ('independent','no_action'):
            # Preserve every training marginal; break all links, or only the action-to-reasons link.
            if mode=='independent':
                states=(np.arange(len(prob))[:,None]>>np.arange(n))&1
                mu=prob@states
                prob=np.prod(np.where(states,mu,1.-mu),axis=1)
            else:
                p=prob.reshape(-1,2)
                prob=(p.sum(0,keepdims=True)*p.sum(1,keepdims=True)).ravel()
        q=raw[:,ids].clip(-12.,12.)
        projected,error=joint.moments(prob,q,5.)
        audit.require(np.isfinite(error),'Projection failed')
        base[:,ids[1:]]=raw[:,ids[1:]]+(projected[:,1:]-q[:,1:])
    return base


def verify(data,root,split):
    s=json.loads((root/'decoder.json').read_bytes())
    x,m,y,g,n=cond.load(data,split)
    audit.require(s==export(joint.population(data,split),m),'Training prior or checkpoint mismatch')
    with np.load(root/'pred.npz',allow_pickle=False) as a:
        audit.require(np.array_equal(a['names'],n) and np.array_equal(a['tau'],m['tau']) and
                      np.array_equal(a['y'],y),'Row or threshold drift')
        pred=a['pred']; z=a['z']
    ix=np.random.default_rng(3417).permutation(len(y));new=np.empty_like(z)
    for part in np.array_split(ix,13): new[part]=read(x['z'][part],x['flip'][part],s)
    np.testing.assert_allclose(new,z,atol=2.e-12,rtol=0.)
    base=layer.signed_readout(x['z'],x['flip'],m['edges'],m['prior'])
    untouched=np.r_[0:4,13:25]
    audit.require(np.array_equal(base[:,untouched],z[:,untouched]) and
                  np.array_equal(base,read(x['z'],x['flip'],s,'off')) and
                  np.array_equal(pred,new>=layer.logit(s['tau'])),'Changed action, side or bit')
    # Count errors independently of the scoring and probability routines.
    f=[]
    for sl in (slice(4),slice(4,25)):
        hit=np.count_nonzero(pred[:,sl]&y[:,sl],axis=0); error=np.count_nonzero(pred[:,sl]^y[:,sl],axis=0)
        f.extend([float(np.mean(2*hit/np.maximum(1,2*hit+error))),float(2*hit.sum()/(2*hit.sum()+error.sum()))])
    return dict(bits=pred.size,protected_bits=len(y)*len(untouched),f1=f,sha=audit.sha(root/'pred.npz'))


def run(data,root,split):
    root.mkdir(exist_ok=False,parents=True)
    labels=joint.population(data,split);x,m,y,g,n=cond.load(data,split);s=export(labels,m)
    audit.save(root/'decoder.json',s)
    rows={'baseline':cond.observe(x,m)['q']}
    for mode in ('joint','no_action','independent','no_pair'):
        rows[mode]=read(x['z'],x['flip'],s,mode)
    z=rows['joint'];tau=np.asarray(m['tau'])
    np.testing.assert_allclose(read(x['z'][:1],x['flip'][:1],s),z[:1],rtol=0,atol=2.e-12)
    with (root/'pred.npz').open('xb') as f:
        np.savez_compressed(f,names=n,y=y,tau=tau,z=z,pred=layer.sigmoid(z)>=tau)
    scores=cond.table(rows,cond.observe(x,m),y,g,tau,4000)
    check=verify(data,root,split)
    np.testing.assert_allclose(check['f1'],scores['joint']['f1'],rtol=0,atol=1.e-14)
    for k in ('independent','no_action','no_pair'):
        scores[k]['joint_minus_control']=audit.bootstrap(y,[layer.sigmoid(rows[j])>=tau for j in (k,'joint')],g,4000)[0]
    extra=subsets(rows,y,g,tau,coverage(data,n,g)) if split=='development' else {}
    audit.save(root/'report.json',dict(primary='joint',n=len(y),mode=split,fit=len(labels),scores=scores,
               subsets=extra,replay=check,archive=cond.H[split],decoder=audit.sha(root/'decoder.json'),
               code={Path(k).name:audit.sha(Path(k)) for k in [__file__,layer.__file__,joint.__file__]},
               independent_test=False,post_selection=True))
    print('verified',check)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--split',choices=['outer','development'],required=True);run(**vars(ap.parse_args()))
