"""Can an image-only reliability signal predict when the global read beats the local one?"""
import argparse
from pathlib import Path
import numpy as np
from ci33_mid_did import load, loss, inner_folds, dec, audit, check, read, digest, count
from ci33_mid_shape import oriented


PLAN=dict(n=3124,folds=5,inner=3,anchor_ridge=128.,tie_strength=[.025,.1],rank=16,
          bins=4,signs=10000,min_win=.35,min_spread=.05,alpha=.05,uses_development=False,
          no_cache=True,selection='pretest only: absolute decisions vs off-policy baseline; no post-hoc deployment')


def standard(x,tr):
    a=x[tr].reshape(-1,x.shape[-1]);return ((x-a.mean(0))/np.maximum(a.std(0),1.e-5)).clip(-5,5)


def pairs(y,g,tr):
    # A regularizer only. No donor, action, or reason label is needed at inference.
    code=y[:,:4]@(1<<np.arange(4));r=y[:,4:]@(1<<np.arange(21));rows=[]
    rng=np.random.default_rng(14107)
    for k in np.unique(code[tr]):
        a=rng.permutation(np.flatnonzero(tr&(code==k)))
        for i in range(1,min(7,len(a))):
            b=np.roll(a,i);ok=(g[a]!=g[b])&(r[a]!=r[b]);rows.append(np.c_[a[ok],b[ok]])
    pairs=np.concatenate(rows);check(len(pairs)>0 and tr[pairs].all(),'Tie split')
    return pairs.T


def anchor(x,y,g,tr,penalties):
    x=standard(x,tr);v=np.concatenate([np.ones_like(x[:,:,:1]),x],axis=2)
    a=v[tr].reshape(-1,v.shape[2]);t=y[tr,2:4].astype(float).ravel();i,j=pairs(y,g,tr)
    delta=(v[i]-v[j]).reshape(-1,a.shape[1]);gram=2*len(a)/len(delta)*(delta.T@delta)
    ridge=np.eye(a.shape[1])*PLAN['anchor_ridge'];ridge[0,0]=0;result={}
    for lam in penalties:
        reg=ridge+lam*gram;b=np.zeros(a.shape[1]);b[0]=dec.logit(t.mean())
        for _ in range(25):
            p=dec.sigmoid(a@b);step=np.linalg.solve((a.T*(p*(1.-p)))@a+reg,a.T@(p-t)+reg@b);b-=step
            if np.linalg.norm(step)<1.e-9:break
        check(np.linalg.norm(step)<1.e-6,'Anchor unconverged');result[lam]=v@b
    return result,len(i)


def geometry(h,scatter,tr,rank):
    # h is already attention-weighted v minus the global mean in the same 128-d space.
    a=h[tr].reshape(-1,h.shape[-1]);mu=a.mean(0);a=a-mu
    eig,basis=np.linalg.eigh(a.T@a/len(a));basis=basis[:,-rank:];d=h-mu;coords=d@basis
    rem=np.maximum(0.,(d*d).sum(2)-(coords*coords).sum(2));outlier=(coords**2/np.maximum(eig[-rank:],1.e-8)).mean(2)
    outlier+=rem/max(1.e-8,eig[:-rank].sum());contrast=((h@basis)**2).sum(2)
    raw=np.log1p(np.stack([outlier,scatter,contrast],axis=2));check(np.isfinite(raw).all(),'Bad geometry')
    return standard(raw,tr),basis


def residuals(z,ctx,geom,adv,tr):
    # Regress within a score cell using only training-fold moments. Pool mirrored directions.
    def bin_of(s):return np.searchsorted(np.quantile(s[tr],[.25,.5,.75]),s)
    cell=4*bin_of(z)+bin_of(ctx);v=np.concatenate((geom,adv[:,:,None]),2)
    stats=np.empty((16,v.shape[2]));fallback=v[tr].mean((0,1))
    for b in range(16):
        ix=tr[:,None]&(cell==b);stats[b]=v[ix].mean(0) if ix.sum()>5 else fallback
    return v-stats[cell]


def empirical(z,contexts,geometries,y,g,folds,cut):
    res=np.empty((*z.shape,4));pred=np.empty_like(z);coef=[];ctx=np.empty_like(z)
    for f in range(5):
        tr=folds!=f;ctx[~tr]=contexts[f][~tr];adv=loss(z,y)-loss(contexts[f],y)
        v=residuals(z,contexts[f],geometries[f],adv,tr);res[~tr]=v[~tr]
        x=v[tr,:,:3].reshape(-1,3);target=v[tr,:,3].reshape(-1)
        beta=np.linalg.solve(x.T@x+128*np.eye(3),x.T@target);coef.append(beta.tolist());pred[~tr]=v[~tr,:,:3]@beta
    # Cluster sign randomization of a conditional covariance diagnostic, not a causal CI test.
    keys,ix=np.unique(g,return_inverse=True);ix=ix.reshape(-1);s=np.zeros((len(keys),3))
    np.add.at(s,ix,(res[:,:,:3]*res[:,:,3:]).sum(1));s/=np.maximum(1.e-12,np.sqrt((s*s).sum(0)))
    stat=np.linalg.norm(s.sum(0));rng=np.random.default_rng(5271);n=0
    for _ in range(40):
        vals=(rng.integers(0,2,(250,len(keys)))*2-1)@s;n+=int((np.linalg.norm(vals,axis=1)>=stat).sum())
    disagree=(ctx>=cut)!=(z>=cut);win=((ctx>=cut)==y)&disagree
    chunks=np.array_split(np.argsort(pred[disagree],kind='stable'),5);rates=[float(win[disagree][i].mean()) for i in chunks]
    p=(n+1)/10001;success=win.sum()/disagree.sum();gap=rates[-1]-rates[0]
    total=np.bincount(ix,weights=disagree.sum(1));correct=np.bincount(ix,weights=win.sum(1));boot=[]
    for _ in range(40):
        w=rng.poisson(1.,size=(100,len(keys)));boot.extend((w@correct/np.maximum(1,w@total)).tolist())
    ci=np.percentile(boot,[2.5,97.5]).tolist()
    return dict(disagree=int(disagree.sum()),won=int(win.sum()),lost=int(disagree.sum()-win.sum()),win_rate=float(success),
                win_ci=ci,by_fifth=rates,spread=gap,conditional_p=p,conditional_norm=float(stat),coef=coef,
                passed=bool(p<PLAN['alpha'] and ci[0]>PLAN['min_win'] and gap>=PLAN['min_spread']))


def assess(x,h,scatter,z,y,g,folds,tau):
    contexts={'ctx':[],'no_tie':[]};geometries=[];records=[]
    for f in range(5):
        tr=folds!=f;check(not set(g[tr])&set(g[~tr]),'Outer overlap');cv=inner_folds(g,tr,f)
        risk=np.zeros(2);grid=PLAN['tie_strength'];nested={lam:np.full((len(y),2),np.nan) for lam in grid+[0.]}
        for j in range(3):
            fit=tr&(cv!=j);valid=cv==j;pred,_=anchor(x,y,g,fit,grid+[0.])
            for lam,v in pred.items():nested[lam][valid]=v[valid]
            for k,lam in enumerate(grid):risk[k]+=loss(pred[lam][valid],y[valid,2:4]).sum()
        lam=grid[int(risk.argmin())];pred,n=anchor(x,y,g,tr,[lam,0.])
        for key,param in [('ctx',lam),('no_tie',0.)]:
            nested[param][~tr]=pred[param][~tr];contexts[key].append(nested[param])
        gg,_=geometry(h,scatter,tr,PLAN['rank']);geometries.append(gg)
        records.append(dict(fold=f,lam=lam,pairs=n,inner_bce=(risk/(2*tr.sum())).tolist()))
    cut=dec.logit(tau);base=count(y,z>=cut);out={}
    for k,contexts_by_fold in contexts.items():
        v=np.stack(contexts_by_fold)[folds,np.arange(len(y))]
        alt=z.copy();alt[:,2:4]=v;check(np.isfinite(alt).all(),'Nonfinite')
        report=empirical(z[:,2:4],contexts_by_fold,geometries,y[:,2:4],g,folds,cut[2:4]);report['f1']=count(y,alt>=cut)
        report['delta_bce']=float((loss(v,y[:,2:4])-loss(z[:,2:4],y[:,2:4])).mean());out[k]=report
        print(k,{key:value for key,value in report.items() if key!='coef'},flush=True)
    return dict(records=records,plan=PLAN,baseline=base,arms=out,step0=out['ctx']['passed'],code=audit.sha(Path(__file__)),
                note='Nested OOF anchor. Group sign diagnostic, not a conditional independence guarantee or deployment score.')


def proxy(data,mid,root):
    t,m,s,z,q,u,y,g,folds,tau,dis=load(data,mid,root);out={}
    for arm,name in enumerate(['true','conditional_sham','permuted']):
        glob=oriented(m[:,arm].reshape(-1,2,3));shape=s[:,arm].reshape(-1,2,3,9)
        # Cheap six-predicate proxy only. This is not the four-epoch action value stream.
        h=oriented((t[:,arm]-m[:,arm]).reshape(-1,2,3));scatter=shape[...,1].mean(-1)
        out[name]=assess(glob,np.concatenate((h,shape[...,2:6].reshape(len(y),2,-1),shape[...,6:9].reshape(len(y),2,-1)),2),
                         scatter,z,y,g,folds,tau)
    audit.save(root/'proxy.json',dict(results=out,scope='Predicate summary proxy only',source=audit.sha(root/'COMPLETE.json')))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for arg in ('data','mid','root'):ap.add_argument('--'+arg,type=Path,required=True)
    proxy(**vars(ap.parse_args()))
