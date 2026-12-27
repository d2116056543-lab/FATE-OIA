"""One-sided witness certificates. A side restriction need not rule out every maneuver."""
import argparse
from pathlib import Path

import numpy as np
from ci33_lift_verify import archive,axis,check,dec,score,audit,digest
from ci33_reflection import fixed_volume
from ci33_source_overlap import sign_test
from ci33_moments import population


PLAN=dict(cal=1312,outer=3124,training=11646,primary='interval',slope_l2=8.,sides='shared',
          thresholds='unchanged',mirror=.25,uses_development=False,
          target=['supported and permitted','restricted without support and not permitted','unresolved'],
          gates='action macro +.002, reason macro nondecreasing, quota A>=8 R>=0, no side loss, '
                'positive net on mixed support, no extra FP among restriction-only, quota p<.05 vs parent and control')


def events(y):
    a=y[:,2:4];s=y[:,13:19].reshape(-1,2,3).any(-1);r=y[:,19:].reshape(-1,2,3).any(-1)
    return a,s,r


def target(y):
    a,s,r=events(y);yes=a&s;no=~a&r&~s
    return np.stack((yes,no,~(yes|no)),2).astype(float)


def features(views):
    a=views[:,0,4:].astype(float);b=views[:,1,dec.PI[4:]].astype(float)
    x=dec.logit((.75*dec.sigmoid(a)+.25*dec.sigmoid(b)).clip(1.e-10,1.-1.e-10))
    parts=[]
    for sl in [slice(9,15),slice(15,21)]:
        q=x[:,sl].reshape(-1,2,3);u=a[:,sl].reshape(-1,2,3);v=b[:,sl].reshape(-1,2,3)
        parts.extend([q.max(2),np.logaddexp.reduce(q,axis=2),np.minimum(u,v).max(2)])
    return np.stack(parts,2)


def probabilities(x,beta):
    z=np.column_stack((x@beta.T,np.zeros(len(x))))
    a=np.exp(z-z.max(1,keepdims=True));return a/a.sum(1,keepdims=True)


def calibrate(x,t):
    x=x.reshape(-1,x.shape[-1]);t=t.reshape(-1,3)
    mu=x.mean(0);sd=x.std(0).clip(.01);x=np.c_[np.ones(len(x)),(x-mu)/sd]
    p=x.shape[1];beta=np.zeros((2,p));reg=np.full_like(beta,PLAN['slope_l2']);reg[:,0]=.001
    def loss(b):return float(-np.sum(t*np.log(probabilities(x,b).clip(1.e-100)))+.5*np.sum(reg*b*b))
    for step in range(60):
        pred=probabilities(x,beta)[:,:2]
        grad=(pred-t[:,:2]).T@x+reg*beta
        if abs(grad).max()<1.e-7:break
        h=np.block([[x.T@((pred[:,i]*((i==j)-pred[:,j]))[:,None]*x) for j in range(2)] for i in range(2)])
        delta=np.linalg.solve(h+np.diag(reg.ravel()),grad.ravel()).reshape(beta.shape)
        rate=1.
        while loss(beta-rate*delta)>loss(beta)+1.e-11 and rate>1.e-6:rate*=.5
        beta-=rate*delta
    check(abs(grad).max()<1.e-6 and np.isfinite(beta).all(),'Certificate fit')
    return dict(mean=mu.tolist(),scale=sd.tolist(),weights=beta.tolist(),n=len(x),steps=step,counts=t.sum(0).tolist())


def posterior(x,fit):
    flat=x.reshape(-1,x.shape[-1]);a=(flat-fit['mean'])/fit['scale']
    return probabilities(np.c_[np.ones(len(a)),a],np.array(fit['weights'])).reshape(-1,2,3)


def project(views,spec,p,mode):
    # Only this function participates in the decision. It never sees the evaluation labels.
    base=axis.read(views[:,0],views[:,1],spec)
    check(p.shape==(len(views),2,3) and (p>=0).all() and abs(p.sum(2)-1).max()<1.e-10,'Invalid posterior')
    if mode=='wrong_side':p=p[:,::-1]
    low=dec.logit(p[:,:,0].clip(1.e-10,1-1.e-10))
    high=dec.logit((1.-p[:,:,1]).clip(1.e-10,1-1.e-10))
    value=base[:,2:4].copy()
    if mode!='ceiling':value=np.maximum(value,low)
    if mode!='floor':value=np.minimum(value,high)
    diff=value-base[:,2:4];v=views.astype(float)
    v[:,0,2:4]+=diff;v[:,1,2:4]+=diff[:,::-1]
    z=axis.read(v[:,0],v[:,1],spec)
    np.testing.assert_allclose(z[:,2:4],value,atol=1.e-12,rtol=0)
    np.testing.assert_array_equal(z[:,np.r_[0:2,4:13]],base[:,np.r_[0:2,4:13]])
    return z


def breakdown(y,old,new):
    a,s,r=events(y);b=old[:,2:4];c=new[:,2:4];out={}
    for tag,m in [('both',s&r),('support',s&~r),('restriction',~s&r),('silent',~s&~r)]:
        fix=(b!=a)&(c==a)&m;harm=(b==a)&(c!=a)&m
        out[tag]=dict(n=int(m.sum()),fix=int(fix.sum()),harm=int(harm.sum()),net=int(fix.sum()-harm.sum()),
                      fp_change=int((m&c&~a).sum()-(m&b&~a).sum()),fn_change=int((m&~c&a).sum()-(m&~b&a).sum()))
    check(sum(d['n'] for d in out.values())==a.size,'Incomplete partition')
    return out


def run(data):
    c,o=[archive(data,data/'ci33_lift01',tag) for tag in ['cal','outer']]
    check(not set(c['group'])&set(o['group']) and c['spec']==o['spec'] and len(c['y'])==1312 and len(o['y'])==3124,'Split')
    train=population(data,'outer');a,s,r=events(train)
    supp=train[:,13:19].reshape(-1,2,3);deny=train[:,19:].reshape(-1,2,3)
    info=dict(positive=int(supp.sum()),opposite=int((supp&~a[:,:,None]).sum()),
              negative=int(deny.sum()),exception=int((deny&a[:,:,None]).sum()),
              exception_with_support=int((deny&(a&s)[:,:,None]).sum()),state_counts=target(train).sum((0,1)).tolist())
    check([info[k] for k in ['positive','opposite','exception']]==[1293,10,386],'Training rule')
    fit=calibrate(features(c['views']['live']),target(c['y']))
    v=o['views']['live'];p=posterior(features(v),fit)
    base=o['live'];pred={'live':base}
    for k in ['floor','ceiling','wrong_side','interval']:pred[k]=project(v,o['spec'],p,k)
    y,g,tau=[o[k] for k in ['y','group','tau']];cut=dec.logit(tau);b=base>=cut
    out=score(base,pred,y,g,tau,4000);stats={};tp={}
    for k,z in pred.items():
        stats[k]=breakdown(y,b,z>=cut);tp[k]=(fixed_volume(z,b)&y).astype(int)
        row=out['scores'][k];gain=(tp[k]-tp['live']).sum(0)
        check(row['equal_tp']==[int(gain[:4].sum()),int(gain[4:].sum())] and
              sum(v['net'] for v in stats[k].values())==row['corrected'][0]-row['harmed'][0],'Ledger')
        print(k,row['f1'][::2],row['equal_tp'],row['corrected'],row['harmed'],gain[2:4],flush=True)
    t={k:sign_test((tp['interval'][:,:4]-v[:,:4]).sum(1),g) for k,v in tp.items() if k!='interval'}
    l=stats['interval'];s=out['scores']['interval'];ref=out['baseline']
    gates=dict(action=s['f1'][0]-ref['f1'][0]>=.002 and s['equal_tp'][0]>=8,
               reason=s['f1'][2]>=ref['f1'][2] and s['equal_tp'][1]>=0,
               side=bool(min((tp['interval']-tp['live']).sum(0)[2:4])>=0),
               strata=l['both']['net']>0 and l['restriction']['fp_change']<=0,
               paired=all(t[k]['tp']>0 and t[k]['p']<.05 for k in ['live','wrong_side']))
    print(info,fit['counts'],gates,l,flush=True)
    out.update(training=info,fit=fit,plan=PLAN,groups=len(set(g)),n=len(y),strata=stats,tests=t,
               calibration=c['source'],evaluation=o['source'],eligible=all(gates.values()),gates=gates,
               probabilities=digest(p.tolist()),code=audit.sha(Path(__file__)),
               scope='Three mutually exclusive events trained on 1312 held-out calibration frames only. '
                     'Predicted interval is a proxy, not a guaranteed bound conditional on the full image. '
                     'The mirror only supplies local reason logits; no action can reinforce its own certificate. '
                     'All final messages are recalculated. No claims on the development set.')
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);data=p.parse_args().data
    audit.save(data/'ci33_certificate.json',run(data))
