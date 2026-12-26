"""Separate marginal semantic predictivity from value conditional on the parent score."""
import argparse
from pathlib import Path

import numpy as np
import ci30_audit as audit
import ci32_rank as rank
from ci30_predicate import sigmoid,logit


def logistic(x,y,reg):
    b=np.zeros(x.shape[1]); d=np.array(reg)
    for _ in range(15):
        p=sigmoid(x@b)
        g=x.T@(p-y)+d*b
        h=(x.T*(p*(1.-p)))@x+np.diag(d)
        b-=np.linalg.solve(h,g)
        if np.linalg.norm(g)<1.e-6: break
    return b


def semantics(q,task,style):
    x=rank.role(q,task)
    if style=='side': return x
    if style=='difference': return x-x.mean(1,keepdims=True)
    if style=='common': return np.repeat(x.mean(1,keepdims=True),2,axis=1)
    raise ValueError(style)


def basic(x,y):
    v=x.reshape(2*len(x),-1)
    mean=v.mean(0); std=v.std(0).clip(.025)
    design=np.c_[np.ones(len(v)),np.tile([1.,0.],len(x)),((v-mean)/std).clip(-4,4)]
    b=logistic(design,y.ravel().astype(float),[.001,.1]+[len(y)*.01]*v.shape[1])
    return [mean.tolist(),std.tolist(),b.tolist()]


def scalar(x,param):
    mean,std,b=map(np.asarray,param)
    return ((x-mean)/std).clip(-4,4)@b[2:]+b[0]+np.array([1.,0.])*b[1]


def conditional(value,m,y):
    # Keep the old threshold fixed: estimate a conditional residual, not a new intercept.
    a=rank.basis(m).reshape(-1,6)
    trend=np.linalg.solve(a.T@a+np.eye(6)*.01,a.T@value.ravel())
    v=value.ravel()-a@trend
    x=np.c_[a,v]
    coef=logistic(x,y.ravel().astype(float),[.01,.1,1.,1.,1.,1.,35.])
    return trend.tolist(),float(coef[-1])


def fit(train,cal,tau,key='aligned',style='side'):
    models={}
    for task,idx in rank.LABELS.items():
        param=basic(semantics(train[key],task,style),train['y'][:,idx])
        var=scalar(semantics(cal[key],task,style),param)
        m=cal['base'][:,idx]-logit(tau[list(idx)])
        trend,w=conditional(var,m,cal['y'][:,idx])
        models[task]=dict(prototype=param,trend=trend,weight=max(0.,w),raw_weight=w,style=style)
    return models


def predict(base,q,tau,model,only=None):
    z=base.copy()
    for task,idx in rank.LABELS.items():
        if only is not None and task not in only: continue
        h=model[task]
        var=scalar(semantics(q,task,h['style']),h['prototype'])
        m=base[:,idx]-logit(tau[list(idx)])
        delta=var-rank.basis(m)@np.array(h['trend'])
        z[:,idx]+=.6*np.tanh(h['weight']*delta/.6)
    return z


def auc(y,v):
    order=np.argsort(v,kind='stable'); yy=y[order];val=v[order]
    end=np.flatnonzero(np.r_[np.diff(val)!=0,True]);a=yy.cumsum()[end];b=end+1-a
    return float(np.diff(np.r_[0,a])@(b-.5*np.diff(np.r_[0,b]))/max(1,a[-1]*b[-1]))


def diagnostic(d,tau,model,ranking):
    result={};q=d['aligned']
    for task,idx in rank.LABELS.items():
        y=d['y'][:,idx];m=d['base'][:,idx]-logit(tau[list(idx)])
        var=scalar(semantics(q,task,'side'),model[task]['prototype'])
        z=rank.predict(d['base'],q,tau,ranking)[:,idx]-d['base'][:,idx]
        a,b=rank.pairs(y,m,d['group'])
        close=(np.abs(m.ravel()[a])<1.)&(np.abs(m.ravel()[b])<1.)
        a,b=a[close],b[close]
        def correct(u): return float(.5+.5*np.sign(u.ravel()[a]-u.ravel()[b]).mean())
        opposite=y[:,0]!=y[:,1]
        def direct(s):
            same=np.sign((s[opposite,0]-s[opposite,1])*(y[opposite,0].astype(float)-y[opposite,1]))
            return float(.5+.5*same.mean())
        result[task]=dict(marginal_auc=[auc(y[:,j],var[:,j]) for j in range(2)],
            directional=direct(var),parent_directional=direct(m),opposite=int(opposite.sum()),
            pairs=len(a),near_parent=correct(m),near_predicate=correct(var),near_v1=correct(z),
            parent_auc=[auc(y[:,j],m[:,j]) for j in range(2)])
    return result


def arms(d,tau,bundle):
    base,q=d['base'],d['aligned']
    real=bundle['aligned']
    out={'baseline':base,'fresh_rank':rank.predict(base,q,tau,bundle['fresh_rank']),
         'fresh_wrong':rank.predict(base,q[:,::-1],tau,bundle['fresh_rank']),
         'transfer':predict(base,q,tau,real),'wrong':predict(base,q[:,::-1],tau,real),
         'fixed':predict(base,d['fixed'],tau,bundle['fixed']),
         'displaced':predict(base,d['displaced'],tau,bundle['displaced'])}
    for name in ('difference','common'):
        out[name]=predict(base,q,tau,bundle[name])
    for task in rank.LABELS: out[task]=predict(base,q,tau,real,[task])
    return out


def run(root):
    data,tau,meta=rank.archive(root)
    audit.require(meta['mode']=='pilot','Separate calibration split required')
    train,cal,d=[data[k] for k in ('fit','cal','outer')]
    bundle={k:fit(train,cal,tau,k) for k in ('aligned','fixed','displaced')}
    bundle['fresh_rank']=rank.fit(cal,tau)
    for name in ('difference','common'): bundle[name]=fit(train,cal,tau,style=name)
    print('conditional weights', {k:round(v['raw_weight'],4) for k,v in bundle['aligned'].items()})
    prior=rank.fit(train,tau)
    diagnostics={k:diagnostic(v,tau,bundle['aligned'],prior) for k,v in data.items()}
    for k,diag in diagnostics.items():
        print(k,'turn',diag['turn'],flush=True)
    out=arms(d,tau,bundle)
    base=sigmoid(out['baseline'])>=tau
    result={}
    for k,z in out.items():
        r=audit.evaluate(d['y'],sigmoid(z)>=tau,sigmoid(z),base)
        result[k]=r
        print(k,np.round(r['f1'],6),np.round(r['mAP'],6),r['equal_tp'],r['corrected'],r['harmed'],flush=True)
    keys=['baseline','transfer','fresh_rank','wrong','fixed','displaced']
    ci=audit.bootstrap(d['y'],[sigmoid(out[k])>=tau for k in keys],d['group'],4000)
    for k,t in zip(keys[1:],ci): result[k]['delta_ci']=t
    np.testing.assert_allclose(predict(d['base'][:1],d['aligned'][:1],tau,bundle['aligned']),out['transfer'][:1],atol=1.e-12,rtol=0.)
    audit.save(root/'transfer.json',dict(models=bundle,primary='transfer',diagnostics=diagnostics,
               program=audit.sha(Path(__file__)),rank=audit.sha(Path(rank.__file__)),
               protocol=meta['identity'],metrics=result))
    print('COMPLETE',audit.sha(root/'transfer.json'),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',required=True,type=Path)
    run(**vars(ap.parse_args()))
