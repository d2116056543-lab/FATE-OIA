"""Subtract matched one-side projections to isolate bilateral predicate information."""
import argparse
from pathlib import Path
import numpy as np
from ci33_coalitions import inputs, dec, audit, score, count, read, RUN
from ci33_moments import population
from ci33_coherence import flags

ROLES=[[13,14,15],[19,20,21],[16,17,18],[22,23,24]]


def estimate(labels):
    a,b,c,d=[labels[:,ids].any(1) for ids in ROLES]
    bits=np.stack([labels[:,2],a,b,labels[:,3],c,d],1)
    flip=bits[:,[3,4,5,0,1,2]]
    # Reflection is a symmetry constraint, not a second independent training example.
    counts=sum(.5*np.bincount(x@(1<<np.arange(6)),minlength=64) for x in (bits,flip))
    u=(np.r_[bits,flip].mean(0)*len(bits)+1)/(len(bits)+2)
    states=np.arange(64)[:,None]>>np.arange(6)&1
    p=(counts+16.*np.prod(np.where(states,u,1.-u),axis=1))/(len(bits)+16.)
    np.testing.assert_allclose(p.reshape(8,8),p.reshape(8,8).T,atol=1.e-13)
    return p


def tilt(prob,target):
    n=target.shape[1];states=(np.arange(len(prob))[:,None]>>np.arange(n))&1
    weights=np.tile([8.,3.,3.],n//3);target=target.clip(-12.,12.)
    q=np.broadcast_to(prob,(len(target),len(prob))).copy();eta=np.zeros_like(target)
    for step in range(180):
        for j in range(n):
            hit=states[:,j].astype(bool);margin=dec.logit((q@states[:,j].astype(float)).clip(1.e-13,1.-1.e-13))
            update=(weights[j]*(target[:,j]-margin)-eta[:,j])/(1.+weights[j]);eta[:,j]+=update
            q*=np.exp(update[:,None]*states[None,:,j]);q/=q.sum(1,keepdims=True)
        if step%5==4:
            m=dec.logit((q@states).clip(1.e-13,1.-1.e-13));res=float(np.abs(eta+weights*(m-target)).max())
            if res<1.e-7:break
    audit.require(res<1.e-6 and np.isfinite(m).all(),'Projection did not converge')
    return m,res


def predict(raw,z,prob,spec,mode):
    # The four soft inputs summarize role activity. No test labels are used by this function.
    q=[dec.logit((1.-np.prod(1.-dec.sigmoid(raw[:,ids]),1)).clip(1.e-8,1.-1.e-8)) for ids in ROLES]
    if mode=='opposite':q=q[2:]+q[:2]
    if mode=='prior':
        u=prob@((np.arange(64)[:,None]>>np.arange(6))&1)
        q=[np.full(len(z),dec.logit(u[j])) for j in [1,2,4,5]]
    target=np.column_stack((raw[:,2],q[0],q[1],raw[:,3],q[2],q[3]))
    single=prob.reshape(8,8).sum(0)
    independent,e0=tilt(single,target.reshape(-1,3))
    if mode=='factorized':prob=np.outer(single,single).ravel()
    joint,e1=tilt(prob,target);delta=(joint-independent.reshape(-1,6))[:,[0,3]]
    x=raw.copy();x[:,2:4]+=delta
    result=dec.signed_readout(x,x[:,dec.PI],spec['edges'],spec['prior']);result[:,4:13]=z[:,4:13]
    np.testing.assert_allclose(result[:,:2],z[:,:2],rtol=0,atol=1.e-12)
    return result,max(e0,e1),np.mean(abs(delta),axis=0).tolist()


def run(data,stage):
    raw,z,y,g,tau,_,src=inputs(data,stage);train=population(data,stage);prob=estimate(train)
    spec=read(data/'ci29_ci33fine01'/'joint_replay.json')['spec'] if stage=='outer' else read(data/RUN/'decoder.json')
    b=z>=dec.logit(tau);rows={};errors={};moves={};summary={}
    for mode in ['coupled','opposite','prior','factorized']:
        a,errors[mode],moves[mode]=predict(raw,z,prob,spec,mode)
        if mode=='factorized':
            np.testing.assert_allclose(a,z,rtol=0,atol=1.e-6);np.testing.assert_array_equal(a>=dec.logit(tau),b)
            continue
        small=predict(raw[:3],z[:3],prob,spec,mode)[0];np.testing.assert_allclose(small,a[:3],rtol=0,atol=1.e-6)
        rows[mode]=a;pred=a>=dec.logit(tau);summary[mode]={}
        for k,m in flags(y).items():
            before=(b!=y)[m,2:4];after=(pred!=y)[m,2:4]
            summary[mode][k]=dict(n=int(m.sum()),fixed=int((before&~after).sum()),harmed=int((~before&after).sum()))
    r=score(z,rows,y,g,tau,4000);s=r['scores']['coupled'];ref=r['baseline']
    gates=dict(action=s['f1'][0]>=ref['f1'][0]+.002 and s['equal_tp'][0]>=8,
               reason=s['f1'][2]>=max(ref['f1'][2]-.0005,.4849884497108696) and s['equal_tp'][1]>=-1,
               controls=all(s['f1'][0]>r['scores'][k]['f1'][0] and s['equal_tp'][0]>r['scores'][k]['equal_tp'][0] for k in ['opposite','prior']))
    r.update(stage=stage,population=len(train),groups=len(set(g)),n=len(y),hash=src,code=audit.sha(Path(__file__)),
             independent_test=False,gates=gates,admit=all(gates.values()),movement=moves,by_reporting=summary,
             estimated_prior=prob.tolist(),max_residual=errors,source='unmodified paired logits at the original thresholds')
    audit.save(data/('ci33_coupling_'+stage+'.json'),r)
    print(stage,gates,errors,flush=True)
    for k,t in r['scores'].items():print(k,t['f1'][::2],t['equal_tp'],summary[k],flush=True)
    return r


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);data=p.parse_args().data
    if run(data,'outer')['admit']:run(data,'development')
