"""Do cross-axis predicate links add anything beyond the complete four-action prior?"""
import argparse
from pathlib import Path
import numpy as np
from ci33_coalitions import inputs, dec, audit, score, read, RUN, axis
from ci33_moments import population
from ci33_coupling import ROLES
from ci33_coherence import flags

STATES=np.arange(256)[:,None]>>np.arange(8)&1
MIRROR=[0,1,3,2,6,7,4,5]
W=np.array([5.,5.,8.,8.,3.,3.,3.,3.])


def estimate(y):
    bits=np.column_stack((y[:,:4],*[y[:,ids].any(1) for ids in ROLES]))
    counts=sum(.5*np.bincount(x@(1<<np.arange(8)),minlength=256) for x in [bits,bits[:,MIRROR]])
    mu=(counts@STATES+1.)/(len(y)+2.)
    p=(counts+16.*np.prod(np.where(STATES,mu,1.-mu),axis=1))/(len(y)+16.)
    np.testing.assert_allclose(p,p[STATES[:,MIRROR]@(1<<np.arange(8))],rtol=0,atol=1.e-13)
    def marginal(cols):
        i=STATES[:,cols]@(1<<np.arange(len(cols)))
        return np.bincount(i,weights=p)[i]
    # Exact null: keep P(A0,A1,A2,A3), P(L+,L-|A2) and P(R+,R-|A3).
    null=marginal([0,1,2,3])*marginal([2,4,5])/marginal([2])*marginal([3,6,7])/marginal([3])
    for s in [[0,1,2,3],[2,4,5],[3,6,7]]:
        ids=STATES[:,s]@(1<<np.arange(len(s)))
        np.testing.assert_allclose(np.bincount(ids,weights=null),np.bincount(ids,weights=p),atol=1.e-13,rtol=0)
    return p,null


def project(p,x):
    x=x.clip(-12.,12.);q=np.broadcast_to(p,(len(x),len(p))).copy();eta=np.zeros_like(x)
    for it in range(180):
        for j,w in enumerate(W):
            # Columns j==1 occupy the second half of every successive block of 2**(j+1) states.
            ones=q.reshape(len(x),-1,2,1<<j)[:,:,1,:]
            m=ones.sum((1,2));move=(w*(x[:,j]-dec.logit(m.clip(1.e-13,1.-1.e-13)))-eta[:,j])/(1.+w)
            eta[:,j]+=move;factor=np.exp(move);ones*=factor[:,None,None]
            q/=q.sum(1,keepdims=True)
        if it%5==4:
            margin=dec.logit((q@STATES).clip(1.e-13,1.-1.e-13));err=float(np.abs(eta+W*(margin-x)).max())
            if err<1.e-7:break
    audit.require(err<1.e-6 and np.all(np.isfinite(margin)),'Residual check')
    return margin[:,:4],err


def corrections(raw,prior,mode):
    ps=[1.-np.prod(1.-dec.sigmoid(raw[:,ids]),1) for ids in ROLES]
    t=np.column_stack((raw[:,:4],dec.logit(np.stack(ps,1).clip(1.e-9,1.-1.e-9))))
    if mode=='opposite':t=t[:,[0,1,2,3,6,7,4,5]]
    if mode=='prior':t[:,4:]=dec.logit(prior[0]@STATES[:,4:])
    m,r=project(prior[0],t);n,s=project(prior[1],t)
    return m-n,max(r,s)


def run(data,stage):
    raw,z,y,g,tau,_,source=inputs(data,stage);labels=population(data,stage);prior=estimate(labels)
    spec=read(data/'ci29_ci33fine01'/'joint_replay.json')['spec'] if stage=='outer' else read(data/RUN/'decoder.json')
    def apply(delta):
        x=raw.copy();x[:,:4]+=delta
        return axis.read(x,x[:,dec.PI],spec)
    np.testing.assert_allclose(apply(0),z,atol=2.e-12,rtol=0.)
    errors={};rows={};moves={};parts={};base=(z>=dec.logit(tau))!=y
    for mode in ('linked','opposite','prior'):
        d,errors[mode]=corrections(raw,prior,mode)
        check=corrections(raw[:8,dec.PI],prior,mode)[0]
        np.testing.assert_allclose(check,d[:8,[0,1,3,2]],atol=1.e-6,rtol=0.)
        moves[mode]=np.abs(d).mean(0).tolist();rows[mode]=apply(d)
        if mode=='linked':rows['no_longitudinal_write']=apply(np.column_stack((np.zeros_like(d[:,:2]),d[:,2:])))
        print(mode,moves[mode],errors[mode],flush=True)
    for k,a in rows.items():
        bad=(a>=dec.logit(tau))!=y;parts[k]={}
        for group,m in flags(y).items():
            parts[k][group]=dict(fix=(base&~bad)[m,:4].sum(0).tolist(),harm=(~base&bad)[m,:4].sum(0).tolist())
    out=score(z,rows,y,g,tau,4000);s=out['scores']['linked'];b=out['baseline']
    gates=dict(action=s['f1'][0]>=b['f1'][0]+.002 and s['equal_tp'][0]>=8,
               reason=s['f1'][2]>=max(b['f1'][2]-.0005,.4849884497108696) and s['equal_tp'][1]>=-1,
               controls=all(s['f1'][0]>out['scores'][k]['f1'][0] and s['equal_tp'][0]>out['scores'][k]['equal_tp'][0] for k in ['opposite','prior']))
    out.update(stage=stage,fit=len(labels),source=source,code=audit.sha(Path(__file__)),independent_test=False,
               n=len(y),groups=len(set(g)),movement=moves,errors=errors,parts=parts,gates=gates,admit=all(gates.values()))
    audit.save(data/('ci33_graph_'+stage+'.json'),out)
    for k,v in out['scores'].items():print(k,v['f1'],v['corrected'],v['harmed'],v['equal_tp'],flush=True)
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);data=p.parse_args().data
    if run(data,'outer')['admit']:run(data,'development')
