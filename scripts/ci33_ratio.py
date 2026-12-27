"""Conditional evidence ratios with matched one-sided marginals and a role-only null."""
import argparse
from pathlib import Path
import numpy as np
from ci33_coalitions import inputs, dec, audit, score, read, RUN
from ci33_moments import SETS,population
from ci33_coherence import flags


BITS=np.arange(64)[:,None]>>np.arange(6)&1
ROLE=BITS[:,:3].any(1).astype(int)+2*BITS[:,3:].any(1)
INDEX=np.array(SETS[2:])
POW=1./np.sqrt(6.)
ANCHOR=8.


def codes(y):
    return y[:,INDEX]@np.r_[64,1<<np.arange(6)]


def estimate(y):
    pair=codes(y);joint=np.bincount(pair@[128,1],minlength=16384).reshape(128,128)
    sym=(joint+joint.T)*.5
    states=np.column_stack((np.repeat([0,1],64),np.tile(BITS,(2,1))))
    mu=(sym.sum(1)@states+1.)/(len(y)+2.)
    base=np.where(states,mu,1.-mu).prod(1)
    p=(sym+16.*np.outer(base,base))/(len(y)+16.)
    # Lift group marginals back to the original alphabet. Both controls retain each
    # direction's complete six-predicate joint, not just six positive frequencies.
    def lift(groups):
        type_id=np.eye(max(groups)+1)[groups];mass=type_id.T@p@type_id
        expand=(p.sum(1)[:,None]*type_id)/mass.sum(1)[None,:]
        q=expand@mass@expand.T
        np.testing.assert_allclose(type_id.T@q@type_id,mass,rtol=0.,atol=2.e-14)
        np.testing.assert_allclose(q.sum(1),p.sum(1),rtol=0.,atol=2.e-14)
        return q
    null=lift(states[:,0]);role=lift(states[:,0]*4+np.tile(ROLE,2))
    assert np.all(p>0) and abs(p.sum()-1.)<1.e-12
    return dict(identity=p,role=role,null=null,prior=p.sum(1)@states[:,1:],seen=sym>0)


def evidence(raw,prior,mode):
    h=(raw[:,INDEX[:,1:]]-dec.logit(prior)).clip(-12.,12.)
    if mode=='opposite':h=h[:,::-1]
    if mode=='silent':h=np.zeros_like(h)
    if mode=='scrambled':h=h[:,:,[1,2,0,4,5,3]]
    s=POW*(h@BITS.T)
    return np.exp(s-s.max(2,keepdims=True))


def likelihood(table,obs):
    # Exact contraction of the full 14-bit table; never instantiate a 3124x16384 tensor.
    left,right=obs[:,0],obs[:,1];out=np.empty((len(left),2,2))
    for a in range(2):
        for b in range(2):
            block=table.reshape(2,64,2,64)[a,:,b,:]
            out[:,a,b]=np.sum((left@block)*right,1)
    return out


def shift(raw,m,mode):
    obs=evidence(raw,m['prior'],mode)
    numerator=m[mode] if mode in ('role','null') else m['identity']
    logbf=np.log(likelihood(numerator,obs))-np.log(likelihood(m['null'],obs))
    # One vote against the established eight-unit action anchor, with no fitted cutoff.
    joint=raw[:,2,None,None]*np.arange(2)[None,:,None]+raw[:,3,None,None]*np.arange(2)[None,None,:]
    joint=joint+logbf/(ANCHOR+1.)
    a,b=np.logaddexp.reduce(joint,axis=2),np.logaddexp.reduce(joint,axis=1)
    return np.stack((a[:,1]-a[:,0],b[:,1]-b[:,0]),1)-raw[:,2:4]


def predict(raw,z,spec,m,mode):
    d=shift(raw,m,mode);x=raw.copy();x[:,2:4]+=d
    a=dec.signed_readout(x,x[:,dec.PI],spec['edges'],spec['prior']);a[:,4:13]=z[:,4:13]
    np.testing.assert_allclose(a[:,:2],z[:,:2],atol=1.e-12,rtol=0.)
    np.testing.assert_allclose(a[:,2:4]-z[:,2:4],d,atol=1.e-12,rtol=0.)
    return a


def run(data,stage):
    raw,z,y,g,tau,_,src=inputs(data,stage);train=population(data,stage);m=estimate(train)
    spec=read(data/'ci29_ci33fine01'/'joint_replay.json')['spec'] if stage=='outer' else read(data/RUN/'decoder.json')
    b=z>=dec.logit(tau);rows={};slices={};shifts={};parts=flags(y);codes_y=codes(y)
    parts['unseen']=~m['seen'][codes_y[:,0],codes_y[:,1]]
    for mode in ('null','silent','identity','role','opposite','scrambled'):
        u=predict(raw,z,spec,m,mode)
        if mode in ('null','silent'):
            np.testing.assert_allclose(u,z,atol=2.e-12,rtol=0.);np.testing.assert_array_equal(u>=dec.logit(tau),b);continue
        np.testing.assert_allclose(predict(raw[:3],z[:3],spec,m,mode),u[:3],rtol=0.,atol=2.e-12)
        np.testing.assert_allclose(shift(raw[:,dec.PI],m,mode)[:,::-1],u[:,2:4]-z[:,2:4],rtol=0.,atol=2.e-12)
        rows[mode]=u;err=(u>=dec.logit(tau))!=y;before=b!=y
        shifts[mode]=np.mean(np.abs(u[:,2:4]-z[:,2:4]),0).tolist();slices[mode]={}
        for tag,keep in parts.items():
            slices[mode][tag]=dict(n=int(keep.sum()),fix=int((before&~err)[keep,2:4].sum()),harm=int((~before&err)[keep,2:4].sum()))
    out=score(z,rows,y,g,tau,4000);s=out['scores']['identity'];base=out['baseline']
    direct={}
    for k,v in rows.items():
        if k=='identity':continue
        ct=audit.evaluate(y,rows['identity']>=dec.logit(tau),dec.sigmoid(rows['identity']),v>=dec.logit(tau))
        direct[k]=dict(delta=np.subtract(s['f1'],out['scores'][k]['f1']).tolist(),equal_tp=ct['equal_tp'])
    gates=dict(action=s['f1'][0]>=base['f1'][0]+.002 and s['equal_tp'][0]>=8 and s['delta_ci'][0][0]>0.,
               reason=s['f1'][2]>=max(.4849884497108696,base['f1'][2]-.0005) and s['equal_tp'][1]>=-1,
               identity=all(q['equal_tp'][0]>=3 and q['delta'][0]>0 for q in direct.values()))
    out.update(stage=stage,fit=len(train),n=len(y),groups=len(set(g)),code=audit.sha(Path(__file__)),source=src,
               counts=int(len(np.unique(codes(train),axis=0))),reflected_counts=int(m['seen'].sum()),independent_test=False,
               power=POW,anchor=ANCHOR,slices=slices,shifts=shifts,matched=direct,gates=gates,admit=all(gates.values()))
    audit.save(data/('ci33_ratio_'+stage+'.json'),out)
    for k,v in out['scores'].items():print(stage,k,v['f1'][::2],v['equal_tp'],slices[k])
    print(gates,direct);return out


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);data=p.parse_args().data
    if run(data,'outer')['admit']:run(data,'development')
