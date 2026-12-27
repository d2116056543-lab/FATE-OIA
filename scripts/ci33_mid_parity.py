"""Is the reversed sign in an old-score residual common to both directions?

Paired, source-held-out pilot only. The label-dependent strata never enter inference.
"""
import argparse
from pathlib import Path
import numpy as np
from ci33_mid_signal import predictions, read_pilot, residual, correlation, select
from ci33_full_verify import audit, check, read, dec, count, score, digest
from ci33_mir_cond import test_delta
from ci33_reflection import ledger


PLAN=dict(seed=13051,folds=5,position='lateral actions only, no writes to the other 23 outputs',
          rms=.25,primary='paired',min_score=.7568,min_tp=10,replications=4000,uses_test=False,
          controls=['sham','permuted','global','even','odd','uncoupled','wrong_context'],
          scope='Exploratory pilot, not a deployment score. No threshold, intercept or scale search.')


def parity(x):
    avg=(x[:,0]+x[:,1])*.5
    return avg,(x[:,0]-x[:,1])*.5


def signs(x,y,g,traces,folds):
    target=y[:,2:4].astype(float);ys=y[:,19:25].astype(float);out={}
    for name,h in traces.items():
        val=np.column_stack([target,ys,x]);r=val.copy()
        if h is not None:
            for f in range(5):
                tr=folds!=f;r[~tr]=residual(h,val,tr)[~tr]
        a,b,t=r[:,:2],r[:,2:8],r[:,8:];c,d=parity(t.reshape(-1,2,3));u,v=parity(a)
        rows=np.repeat(a,3,1);opp=np.repeat(a[:,::-1],3,1)
        out[name]=dict(own=correlation(rows,t).tolist(),other=correlation(opp,t).tolist(),
                   matched=correlation(b,t).tolist(),even=correlation(u[:,None],c).tolist(),odd=correlation(v[:,None],d).tolist())
    return out


def design(r,old,mode):
    # Even evidence changes both directions; odd evidence changes their log-odds difference.
    # Products encode whether the new evidence is already visible to the old predicate.
    c,d=parity(r);s,t=parity(old)
    if mode=='wrong_context':s=np.roll(s,1,1);t=np.roll(t,1,1)
    even=np.c_[c,c*s,d*t];odd=np.c_[d,d*s,c*t]
    if mode=='even':odd=odd[:,:0]
    if mode=='odd':even=even[:,:0]
    if mode=='uncoupled':even,odd=c,d
    return np.stack((np.c_[even,odd],np.c_[even,-odd]),1)


def fit(z,q,x,y,tr,mode):
    # All learned moments come from the training prefixes of this fold.
    h=residual(z,x,tr).reshape(-1,2,3);s=dec.sigmoid(q[:,19:25]).reshape(-1,2,3)
    def norm(a):
        b=a[tr].reshape(-1,3);return ((a-b.mean(0))/np.maximum(.05,b.std(0))).clip(-4.,4.)
    d=design(norm(h),norm(s),mode);b=d[tr].reshape(-1,d.shape[-1])
    d=(d-b.mean(0))/np.maximum(.10,b.std(0));d=d.clip(-4.,4.);d-=d[tr].mean((0,1))
    a=d[tr].reshape(-1,d.shape[-1]);offset=z[tr,2:4].reshape(-1);target=y[tr,2:4].astype(float).reshape(-1)
    coef=np.zeros(a.shape[1]);reg=np.eye(len(coef))*len(coef)/PLAN['rms']**2
    for _ in range(32):
        p=dec.sigmoid(offset+a@coef)
        step=np.linalg.solve((a.T*(p*(1.-p)))@a+reg,a.T@(p-target)+reg@coef);coef-=step
        if np.linalg.norm(step)<1.e-9:break
    check(np.linalg.norm(step)<1.e-7 and np.isfinite(coef).all(),'Fit failed')
    return d@coef,coef


def run(data,root):
    m,parts=predictions(data,root);p,_,y,g,names,meta=part=parts['outer'];z,q,spec,dis=read_pilot(data,part)
    tau=np.asarray(meta['tau']);cut=dec.logit(tau);gate=read(root/'gate.json');k,a=select(gate)
    check(gate['identity']==m['identity'] and gate['source']==audit.sha(root/'cal.npz') and
          all(j in k and a[list(k).index(j)]==0 for j in range(15,21)),'Not all six restrictions admitted')
    keys,ix=np.unique(g,return_inverse=True);folds=np.random.RandomState(PLAN['seed']).permutation(len(keys))[ix.reshape(-1)]%5
    feat=dec.logit(p[:,:,15:].clip(1.e-6,1.-1.e-6));x=feat[:,0]
    traces=dict(raw=None,action_no_message=q[:,:4],action=z[:,:4],predicate=q[:,4:],all_unprojected=q,all_deployed=z)
    sign=signs(x,y,g,traces,folds);models={};outputs={};comparison={}
    for name in [PLAN['primary'],*PLAN['controls']]:
        arm={'sham':1,'permuted':2,'global':3}.get(name,0);v=z.copy();coefs=[]
        for f in range(5):
            tr=folds!=f;check(not set(g[tr])&set(g[~tr]),'Prefix overlap')
            shift,b=fit(z,q,feat[:,arm],y,tr,name);v[~tr,2:4]+=shift[~tr];coefs.append(b.tolist())
        np.testing.assert_array_equal(v[:,np.r_[0:2,4:25]],z[:,np.r_[0:2,4:25]])
        models[name]=coefs;outputs[name]=v
    report=score(z,outputs,y,g,tau,PLAN['replications']);base=report['baseline']['f1']
    for name,v in outputs.items():
        row=report['scores'][name];check(row['f1']==count(y,v>=cut) and row['f1'][2:]==base[2:],'Protected labels')
        row['strata']=ledger(v,z,y,cut,dis)
        def loss(h):return np.logaddexp(0.,np.where(y[:,2:4],-h[:,2:4],h[:,2:4]))
        ld=loss(v)-loss(z);row['loss']=float(ld.mean());row['by_fold']=[float(ld[folds==i].mean()) for i in range(5)]
        if name in PLAN['controls']:comparison[name]=test_delta(y,outputs['paired'],z>=cut,v,g)
        print(name,row['f1'][::2],row['equal_tp'],row['corrected'][0],row['harmed'][0],row['loss'],row['delta_ci'][0],flush=True)
    first=report['scores']['paired'];gates=dict(action=first['f1'][0]>=PLAN['min_score'] and first['delta_ci'][0][0]>0,
          rank=first['equal_tp'][0]>=PLAN['min_tp'],risk=first['loss']<0,
          specific=all(comparison[k]['tp']>0 and comparison[k]['p']<.05 for k in ('sham','global','wrong_context')))
    report.update(plan=PLAN,sign=sign,comparisons=comparison,models=models,gates=gates,admit=all(gates.values()),
                  identity=m['identity'],order=digest(names.tolist()),n=len(y),groups=len(keys),code=audit.sha(Path(__file__)),
                  pilot=audit.sha(data/'ci29_ci33fine01'/'pred.npz'),gate=audit.sha(root/'gate.json'))
    for name,r in sign.items():print(name,'own',np.round(r['own'],3),'even',np.round(r['even'],3),'odd',np.round(r['odd'],3))
    print('GATES',gates);audit.save(root/'pair_residual.json',report)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--data',type=Path,required=True);parser.add_argument('--root',type=Path,required=True)
    run(**vars(parser.parse_args()))
