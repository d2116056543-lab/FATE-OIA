"""Fit action-relative spatial predicate contrasts without changing parent cutoffs."""
import argparse
import json
from pathlib import Path
import numpy as np
import ci30_audit as audit
from ci30_predicate import sigmoid, logit

SEED=282113
LABELS={'turn':(2,3),'vehicle':(19,22),'lane':(20,23),'line':(21,24)}


def role(q,task):
    # Each feature is a named predicate rate or a soft conjunction, not a latent RGB channel.
    b,s,c=(q[:,:,:,j,:].astype(float) for j in range(3))
    road=s[...,1]; surface=s[...,0]+road
    barrier=b[...,3]+b[...,5]; occupancy=s[...,2]+s[...,7]
    base=[road,s[...,0],b[...,0],b[...,1],c[...,0],s[...,5],b[...,5],b[...,6]]
    states=[road*(1.-occupancy),road*occupancy,barrier*surface,b[...,4]*surface]
    if task=='vehicle': terms=[s[...,2],s[...,7],b[...,2],b[...,7],c[...,2],road,*states[:2]]
    elif task=='lane': terms=[*base,b[...,3],b[...,4],*states]
    elif task=='line': terms=[b[...,3],s[...,3],b[...,4],s[...,4],b[...,5],road,*states[2:]]
    elif task=='turn': terms=[*base,b[...,3],b[...,4],occupancy,b[...,2],c[...,2],*states]
    else: raise ValueError(task)
    return np.sqrt(np.stack(terms,-1).clip(0,2)+1.e-4).reshape(len(q),2,-1)


def basis(m):
    left=np.broadcast_to(np.array([1.,0.]),m.shape)
    u=np.tanh(m/2.)
    return np.stack([np.ones_like(m),left,u,u*u,u**3,u*left],-1)


def project(x,m,params=None):
    a=basis(m).reshape(-1,6)
    v=x.reshape(len(a),-1)
    if params is None:
        slope=np.linalg.solve(a.T@a+np.eye(6)*.001,a.T@v)
        scale=(v-a@slope).std(0).clip(.025)
    else:
        slope,scale=map(np.asarray,params)
    norm=((v-a@slope)/scale).clip(-4.,4.).reshape(x.shape)
    return norm,(slope.tolist(),scale.tolist())


def pairs(y,m,group):
    # Pair only different sources on the same side at similar fixed-parent margins.
    rng=np.random.default_rng(SEED)
    pairs_by_side=[]
    for j in range(2):
        v=m[:,j]; pos=np.flatnonzero(y[:,j] & (np.abs(v)<2.5))
        neg=np.flatnonzero(~y[:,j]); neg=neg[np.argsort(v[neg])]
        a=np.repeat(pos,5)
        lo,hi=[np.searchsorted(v[neg],v[a]+s) for s in (-.4,.4)]
        k=lo+np.floor(rng.random(len(a))*(hi-lo)).astype(int)
        a,b=a[hi>lo],neg[k[hi>lo]]
        good=group[a]!=group[b]
        pairs_by_side.extend(zip(2*a[good]+j,2*b[good]+j))
    audit.require(len(pairs_by_side)>10,'Not enough matched examples')
    return np.asarray(pairs_by_side).T


def learn(x,y,m,group,opposite=True):
    flat=x.reshape(2*len(x),-1)
    a,b=pairs(y,m,group)
    z=flat[a]-flat[b]; offset=m.ravel()[a]-m.ravel()[b]
    w=np.exp(-.5*(m.ravel()[a]/1.3)**2)
    w/=w.sum()
    diff=y[:,0]!=y[:,1]
    if opposite and diff.any():
        side=2*y[diff,0].astype(float)-1.
        dz=(x[diff,0]-x[diff,1])*side[:,None]
        dm=(m[diff,0]-m[diff,1])*side
        z=np.vstack([z,dz]); offset=np.r_[offset,dm]
        w=np.r_[.70*w,np.full(len(dm),.30/len(dm))]
    beta=np.zeros(x.shape[-1]); penalty=.3+350./len(a)
    for _ in range(7):
        p=sigmoid(offset+z@beta)
        grad=z.T@((p-1)*w)+penalty*beta
        hessian=(z.T*(p*(1-p)*w))@z+penalty*np.eye(len(beta))
        beta-=np.linalg.solve(hessian,grad)
        if np.linalg.norm(grad)<1.e-8: break
    return beta,dict(pairs=len(a),asymmetric=int(diff.sum()),norm=float(np.linalg.norm(beta)))


def fit(train,tau,key='aligned',opposite=True):
    model={}
    for task,idx in LABELS.items():
        m=train['base'][:,idx]-logit(tau[list(idx)])
        x,params=project(role(train[key],task),m)
        beta,diag=learn(x,train['y'][:,idx],m,train['group'],opposite=opposite)
        model[task]=dict(projection=params,weights=beta.tolist(),diagnosis=diag)
    return model


def predict(base,q,tau,model,mode='joint'):
    audit.require(q.shape==(len(base),2,3,3,8) and np.isfinite(q).all() and
                  (q>=0).all() and (q<=1.0001).all(), 'Invalid predicate probabilities')
    audit.require(mode in ('joint','side_swap','action','reason','diff','common','off'),'Bad mode')
    score=base.copy()
    if mode=='off': return score
    if mode=='side_swap': q=q[:,::-1]
    for task,idx in LABELS.items():
        if mode=='action' and task!='turn' or mode=='reason' and task=='turn': continue
        m=base[:,idx]-logit(tau[list(idx)])
        v=model[task]
        x,_=project(role(q,task),m,v['projection'])
        delta=x@np.asarray(v['weights'])
        if mode=='diff': delta=delta-delta.mean(1,keepdims=True)
        if mode=='common': delta=np.broadcast_to(delta.mean(1,keepdims=True),m.shape)
        score[:,idx]+=.6*np.tanh(delta/.6)
    return score


def archive(root):
    read=lambda k: json.loads((root/k).read_bytes())
    end=read('COMPLETE.json');meta=read('manifest.json')
    audit.require(end['identity']==meta['identity'] and end['exact'] and meta['single_model']
                  and meta['view']==[.75,.25] and meta['mode'] in ('pilot','full'),'Observation protocol')
    pilot=meta['mode']=='pilot'
    audit.require(meta['parent']==(audit.PILOT if pilot else audit.FINAL),'Wrong parent')
    expected={'fit':11646,'cal':1312,'outer':3124} if pilot else {'fit':16082,'outer':4572}
    data={}
    for name,n in expected.items():
        file=name+'.npz'
        audit.require(audit.sha(root/file)==end['files'][file],'Archive changed')
        with np.load(root/file,allow_pickle=False) as a:
            d={k:a[k] for k in a.files}
        audit.require(len(set(d['names']))==n and d['base'].shape==d['y'].shape==(n,25) and
                      d['y'].dtype==bool and np.isfinite(d['base']).all(),'Bad coverage')
        audit.require(all(Path(s).stem.split('_')[0]==g for s,g in zip(d['names'],d['group'])),'Group identity')
        for other in data.values():
            audit.require(not set(d['names'])&set(other['names']),'Duplicate sample')
            if pilot: audit.require(not set(d['group'])&set(other['group']),'Duplicate source')
        data[name]=d
    return data,np.array(meta['tau']),meta


def table(d,tau,models):
    base=d['base']; q=d['aligned']; y=d['y']; bits=sigmoid(base)>=tau
    v=models['aligned']
    predictions={'baseline':base,'joint':predict(base,q,tau,v)}
    for k in ('side_swap','action','reason','diff','common'):
        predictions[k]=predict(base,q,tau,v,k)
    for k in ('fixed','displaced','no_intra'):
        predictions[k]=predict(base,d[k] if k in d else q,tau,models[k])
    audit.require(np.array_equal(predictions['action'][:,4:],base[:,4:]) and
                  np.array_equal(predictions['reason'][:,:4],base[:,:4]),'Path isolation')
    np.testing.assert_allclose(predict(base[:1],q[:1],tau,v),predictions['joint'][:1],atol=1.e-12,rtol=0.)
    out={}
    for k,z in predictions.items():
        b=sigmoid(z)>=tau
        r=audit.evaluate(y,b,sigmoid(z),bits)
        r['mean_delta']=(z-base).mean(0).tolist()
        out[k]=r
        print(k,np.round(r['f1'],6),np.round(r['mAP'],6),r['equal_tp'],r['corrected'],r['harmed'],flush=True)
    return out,predictions


def run(root):
    data,tau,meta=archive(root)
    models={k:fit(data['fit'],tau,k) for k in ('aligned','fixed','displaced')}
    models['no_intra']=fit(data['fit'],tau,opposite=False)
    report=dict(protocol=meta['identity'],script=audit.sha(Path(__file__)),primary='joint',training='fit only',
                mode=meta['mode'],tau=tau.tolist(),models=models,metrics={})
    for tag in ('cal','outer'):
        if tag not in data: continue
        print(tag,flush=True)
        d=data[tag];result,z=table(d,tau,models)
        if tag=='outer':
            expected=[.745427,.0] if meta['mode']=='pilot' else [.752482,.484988]
            audit.require(abs(result['baseline']['f1'][0]-expected[0])<5.e-7,'Baseline mismatch')
            if expected[1]: audit.require(abs(result['baseline']['f1'][2]-expected[1])<5.e-7,'Reason mismatch')
            keys=['baseline','joint','fixed','displaced','side_swap','no_intra']
            ci=audit.bootstrap(d['y'],[sigmoid(z[k])>=tau for k in keys],d['group'],4000)
            for k,t in zip(keys[1:],ci): result[k]['delta_ci']=t
        report['metrics'][tag]=result
    audit.save(root/'rank.json',report)
    print('COMPLETE',audit.sha(root/'rank.json'),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',required=True,type=Path)
    run(**vars(ap.parse_args()))
