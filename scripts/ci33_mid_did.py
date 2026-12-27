"""Nested source-fold diagnostics for scale-by-side contrasts. No test-set access."""
import argparse
from pathlib import Path
import numpy as np
from ci33_mid_signal import predictions, read_pilot, residual, correlation
from ci33_full_verify import audit, check, read, dec, digest, count, score
from ci33_reflection import fixed_volume, ledger
from ci33_mir_cond import test_delta


PLAN=dict(seed=13051,folds=5,inner=3,grid=[[64.,.25],[64.,.5],[256.,.25],[256.,.5]],
          primary='scale_side',controls=['sham','permuted','global','top','ungated','bin_perm'],
          primary_tp=6,vs_control=4,p=.05,rate=.001,uses_development=False,replications=4000)
SIDES=np.array([3,4,5,0,1,2])


def load(data,mid,root):
    m,parts=predictions(data,mid);p,_,y,g,names,meta=part=parts['outer']
    z,q,spec,dis=read_pilot(data,part);info=read(root/'manifest.json');end=read(root/'COMPLETE.json')
    check(info['identity']==end['identity']==digest({k:v for k,v in info.items() if k!='identity'}) and
          info['parent']==audit.sha(mid/'COMPLETE.json') and info['gate']==audit.sha(mid/'gate.json') and
          info['code']==audit.sha(Path(__file__).with_name('ci33_mid_scales.py')) and
          info['order']==digest(names.tolist()) and not info['plan']['uses_development'] and
          end['n']==len(y)==3124 and end['exact']==3124*5*2*21 and not list(root.glob('*.part')) and
          end['sha']==audit.sha(root/'summary.npz'),'Damaged scale archive')
    np.testing.assert_array_equal(dec.SIDE[15:]-15,SIDES)
    with np.load(root/'summary.npz',allow_pickle=False) as a,np.load(mid/'outer.npz',allow_pickle=False) as b:
        np.testing.assert_array_equal(a['names'],names);np.testing.assert_array_equal(a['replay'],b['logits'])
        check(str(a['identity'])==end['identity'] and np.isfinite(a['stats']).all(),'Replay summary')
        t=a['replay'][:,:3,:,15:].astype(float);stats=a['stats'].astype(float)
    def fuse(x):return .75*x[:,:,0]+.25*x[:,:,1][:,:,SIDES]
    np.testing.assert_array_equal(fuse(dec.sigmoid(t)),p[:,:3,15:])
    # The statistic is affine before the probability link: form contrasts in logit units.
    top=fuse(t);glob=fuse(stats[...,0]);check((top>=glob-1.e-5).all(),'Negative local excess')
    u=np.prod(1-dec.sigmoid(q[:,19:25]).reshape(-1,2,3),axis=2)
    keys,ix=np.unique(g,return_inverse=True);check(len(keys)==1941,'Prefixes')
    folds=np.random.RandomState(PLAN['seed']).permutation(len(keys))[ix.reshape(-1)]%5
    return top,glob,fuse(stats),z,q,u,y,g,folds,np.asarray(meta['tau']),dis


def features(t,g):
    def split(x):
        a=x.reshape(len(x),2,3);return .5*(a+a[:,::-1]),a-a[:,::-1]
    ge,gd=split(g);ce,cd=split(t-g);te,td=split(t)
    return np.stack([ge,ce,cd,gd,te,td],2)


def matrix(x,u,tr,mode):
    pos={'global':[0,3],'top':[4,5]}.get(mode,[0,1,2]);v=x[:,:,pos]
    block=v[tr].reshape(-1,len(pos),3);mu=block.mean(0);mu[-1]=0.
    b=((v-mu)/np.maximum(.0001,block.std(0))).clip(-5.,5.)
    base=b.reshape(len(x),2,-1)
    if mode=='ungated':return base
    return np.concatenate([base*u[...,None],b[:,:,-1]*(1-u[...,None])],axis=-1)


def fit(h,z,y,tr,reg,cap):
    a=h[tr].reshape(-1,h.shape[-1]);off=z[tr].ravel();target=y[tr].ravel();b=np.zeros(a.shape[1])
    penalty=np.eye(len(b))*reg
    for _ in range(32):
        p=dec.sigmoid(off+a@b);step=np.linalg.solve((a.T*(p*(1-p)))@a+penalty,a.T@(p-target)+penalty@b)
        b-=step
        if np.linalg.norm(step)<1.e-10:break
    check(np.linalg.norm(step)<1.e-7,'Fit convergence')
    change=cap*np.tanh((h@b)/cap);a=z[tr];r=a+change[tr];goal=dec.sigmoid(a).mean(0)
    center=np.zeros(2)
    for _ in range(12):
        pred=dec.sigmoid(r-center);center+=(pred.mean(0)-goal)/np.maximum(1.e-10,(pred*(1-pred)).mean(0))
    np.testing.assert_allclose(dec.sigmoid(r-center).mean(0),goal,atol=2.e-12,rtol=0)
    return change-center,dict(coef=b.tolist(),center=center.tolist(),reg=reg,cap=cap)


def loss(a,y):return np.logaddexp(0.,np.where(y,-a,a))


def bins(x,z,u,tr,g,seed):
    # Negative control only: matched unlabeled donors from the same evaluation fold.
    out=x.copy();rng=np.random.default_rng(seed);moved=0
    for side in [0,1]:
        def code(a):return np.searchsorted(np.quantile(a[tr,side],[.25,.5,.75]),a[:,side])
        strata=4*code(z)+code(u)
        for k in range(16):
            ix=np.flatnonzero((~tr)&(strata==k));n=len(ix)
            if n<2:continue
            keys,inv,c=np.unique(g[ix],return_inverse=True,return_counts=True);bound=int(c.max())
            if 2*bound>n:continue
            ix=ix[np.argsort(rng.permutation(len(keys))[inv.reshape(-1)],kind='stable')]
            src=np.roll(ix,rng.integers(bound,n-bound+1));check(not (g[ix]==g[src]).any(),'Donor overlap')
            out[ix,side]=x[src,side];moved+=n
    np.testing.assert_array_equal(out[tr],x[tr]);return out,moved


def inner_folds(g,tr,f):
    k,ix=np.unique(g[tr],return_inverse=True);v=np.full(len(tr),-1)
    v[tr]=np.random.RandomState(PLAN['seed']+41+f).permutation(len(k))[ix.reshape(-1)]%PLAN['inner']
    return v


def estimate(x,u,z,y,g,folds,mode,transform=matrix):
    out=np.full_like(z,np.nan);records=[]
    for f in range(5):
        tr=folds!=f;va=~tr;inner=inner_folds(g,tr,f);risk=np.zeros(len(PLAN['grid']))
        check(not set(g[tr])&set(g[va]),'Outer overlap')
        for j in range(PLAN['inner']):
            t=tr&(inner!=j);v=inner==j;check(not set(g[t])&set(g[v]),'Inner overlap')
            h=transform(x,u,t,mode)
            for i,(reg,cap) in enumerate(PLAN['grid']):
                diff,_=fit(h,z,y,t,reg,cap);risk[i]+=loss(z[v]+diff[v],y[v]).sum()
        xx,moved=bins(x,z,u,tr,g,511+f) if mode=='bin_perm' else (x,0)
        h=transform(xx,u,tr,mode);diff,rec=fit(h,z,y,tr,*PLAN['grid'][int(risk.argmin())]);out[va]=z[va]+diff[va]
        rec.update(fold=f,n=int(va.sum()),prefixes=len(set(g[va])),moved=moved,inner_bce=(risk/(2*tr.sum())).tolist(),
                   bce_delta=float((loss(out[va],y[va])-loss(z[va],y[va])).mean()))
        records.append(rec)
    check(np.isfinite(out).all(),'Missing fold');return out,records


def describe(x,z,u,y,folds):
    values=np.concatenate([(y[:,2:4]-dec.sigmoid(z[:,2:4]))[...,None],x[:,:,:4].reshape(-1,2,12)],2)
    result={}
    for key,control,mask in [('action',z[:,:4],u>=0),('all',z,u>=0),('silent',z[:,:4],u>.5),('reported',z[:,:4],u<=.5)]:
        flat=values.reshape(len(z),-1);r=np.empty_like(flat)
        for f in range(5):
            tr=folds!=f;r[~tr]=residual(control,flat,tr)[~tr]
        d=r.reshape(values.shape)[mask];result[key]=dict(bits=len(d),correlations=correlation(d[:,1:],d[:,:1]).reshape(4,3).tolist())
    return result


def evaluate(z,outputs,y,g,tau,dis,u,primary,strong):
    cut=dec.logit(tau);before=z>=cut;table=score(z,outputs,y,g,tau,PLAN['replications']);base=table['baseline']['f1'];cmp={}
    for k,v in outputs.items():
        row=table['scores'][k];np.testing.assert_array_equal(v[:,np.r_[0:2,4:25]],z[:,np.r_[0:2,4:25]])
        check(row['f1']==count(y,v>=cut) and row['f1'][2:]==base[2:],'Protected output drift')
        eq=fixed_volume(v,before);hit=(eq&y).astype(int)-(before&y).astype(int);r=hit[:,2:4]
        row['sides']=r.sum(0).tolist();row['silent_tp']=int(r[u>.5].sum());row['reported_tp']=int(r[u<=.5].sum())
        row['max_rate']=float(np.abs((v>=cut).mean(0)-before.mean(0)).max());row['strata']=ledger(v,z,y,cut,dis)
        row['bce']=float((loss(v[:,2:4],y[:,2:4])-loss(z[:,2:4],y[:,2:4])).mean())
        if k!=primary:cmp[k]=test_delta(y,outputs[primary],before,v,g)
        print(k,round(row['f1'][0],7),row['sides'],row['corrected'][0],row['harmed'][0],row['silent_tp'],round(row['bce'],7),flush=True)
    r=table['scores'][primary];gates=dict(improves=r['f1'][0]>base[0] and r['f1'][2]>=base[2],
          rank=r['equal_tp'][0]>=PLAN['primary_tp'] and min(r['sides'])>0 and min(c['rank'] for c in r['decomposition']['classes'][2:4])>0,
          rate=r['max_rate']<=PLAN['rate'],silent=r['silent_tp']>0,agree=r['strata']['agree']['equal_tp']['action']>=0,
          strong=all(cmp[k]['tp']>=PLAN['vs_control'] and cmp[k]['p']<PLAN['p'] for k in strong))
    print('GATES',gates,'PAIRED',cmp,flush=True);return dict(table,comparison=cmp,gates=gates,admit=all(gates.values()))


def run(data,mid,root):
    t,m,_,z,q,u,y,g,folds,tau,dis=load(data,mid,root);out={};records={}
    diag=describe(features(t[:,0],m[:,0]),z,u,y,folds)
    for mode in [PLAN['primary'],*PLAN['controls']]:
        a={'sham':1,'permuted':2}.get(mode,0);x=features(t[:,a],m[:,a]);v=z.copy()
        v[:,2:4],records[mode]=estimate(x,u,z[:,2:4],y[:,2:4],g,folds,mode);out[mode]=v
    res=evaluate(z,out,y,g,tau,dis,u,PLAN['primary'],['sham','global','bin_perm'])
    res.update(plan=PLAN,records=records,diagnostic=diag,code=audit.sha(Path(__file__)),source=audit.sha(root/'COMPLETE.json'),
               fold=digest(folds.tolist()),n=len(y),prefixes=len(set(g)),scope='Exploratory nested training holdout only.')
    audit.save(root/'did.json',res)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for arg in ('data','mid','root'):ap.add_argument('--'+arg,type=Path,required=True)
    run(**vars(ap.parse_args()))
