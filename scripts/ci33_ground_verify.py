"""Evaluate incremental predicate validity, not spatial ground truth or deployment gains."""
from pathlib import Path
import argparse
import json
import numpy as np
from ci33_addr_verify import audit, check, read, digest, count, cond, dec, axis, ap


ID='66bb9029dc1c44e98811abb7bb580f40c9bea4468310e4021d9832ae1b7adbc3'
OWNER=np.array([0]*3+[1]*6+[2]*3+[3]*3+[2]*3+[3]*3)
SIGN=np.array([1.]*15+[-1.]*6)
ARMS=['scores','full','wrong','loo','impact','five']


def load(data,root,part):
    m=read(root/'manifest.json');p=m['plan'];end=read(root/'COMPLETE.json');spec=m['spec']
    check(ID==m['identity']==end['identity']==digest({k:v for k,v in m.items() if k!='identity'}),'ID')
    check(not p['cache'] and not p['uses_development'] and p['trigger']==.30 and p['threshold']==.015 and
          m['weight']==read(data/'ci29_ci33fine01/COMPLETE.json')['trained']['paired'] and
          m['spec']==read(data/'ci29_ci33fine01/joint_replay.json')['spec'],'Wrong model')
    check(all(audit.sha(Path(__file__).with_name(k))==h for k,h in m['code'].items()),'Changed source')
    events=[json.loads(row) for row in (root/'events.jsonl').read_bytes().splitlines()]
    check(events[-1]['event']=='complete' and events[-1]['identity']==ID and
          all(max(e['n'] for e in events if e['event']==s)==k for s,k in [('cal',1312),('outer',3124)]),'Partial run')
    path=root/(part+'.npz');check(audit.sha(path)==end['results'][part]['sha'] and not list(root.glob('*.part')),'Archive')
    _,meta,y,g,names=cond.load(data,part);tau=np.array(meta['tau']);cut=dec.logit(tau)
    with np.load(path,allow_pickle=False) as f:
        lookup={name:i for i,name in enumerate(f['names'])};ix=np.asarray([lookup[k] for k in names])
        check(len(lookup)==len(y)==len(f['names']),'Duplicate');np.testing.assert_array_equal(f['y'][ix],y)
        v,early,x=[f[k][ix].astype(float) for k in ['views','field','stats']]
    check(x.shape==(len(y),2,21,15) and np.isfinite(x).all() and (x[:,:,:,[0,5,7,12,13]]>=0).all()
          and (x[:,:,:,[0,5,7,12,13]]<1.00001).all(),'Invalid metrics')
    check(np.array_equal(OWNER[dec.SIDE],np.array([0,1,3,2])[OWNER]),'Mirror mapping')
    np.testing.assert_allclose(x[...,11],(x[...,9]+x[...,10])*SIGN,atol=2.e-6)
    np.testing.assert_allclose(x[...,2],dec.sigmoid(v[:,:,4:])*(1-dec.sigmoid(SIGN*early[:,:,OWNER])),atol=2.e-7)
    z=axis.read(v[:,0],v[:,1],spec);field=axis.read(early[:,0],early[:,1],spec)
    check(count(y,z>=cut)==end['results'][part]['f1'],'Readout')
    if part=='outer':
        with np.load(data/'ci29_ci33fine01/pred.npz',allow_pickle=False) as a:
            np.testing.assert_array_equal(a['names'],names);ref=axis.read(a['paired_native'],a['paired_flip'],spec)
            check(int(((z>=cut)!=(ref>=cut)).sum())==end['results'][part]['bits'],'Wrong local replay')
    t=.75*x[:,0]+.25*x[:,1][:,dec.SIDE];prob=.75*dec.sigmoid(v[:,0,4:])+.25*dec.sigmoid(v[:,1,4:][:,dec.SIDE])
    return dict(prob=prob,stats=t,early=field,live=z,y=y,group=g,tau=tau,names=names)


def table(a):
    # Include the same raw score, early and late action scores in every augmented arm.
    # The conflict score is also provided to the control: it is not fresh image evidence.
    p=a['prob'];t=a['stats'];i,j=np.nonzero((p>.30)&(np.arange(21)>=9));side=OWNER[j]
    y=a['y'][i,j+4];g=a['group'][i];role=(j>=15).astype(int);k=t[i,j]
    h=np.stack((dec.logit(p[i,j].clip(1.e-7,1.-1.e-7)),a['early'][i,side],a['live'][i,side],k[:,2],
                (j%3==1).astype(float),(j%3==2).astype(float)),1)
    features=dict(scores=h,full=np.c_[h,k[:,[0,1,3,4]]],wrong=np.c_[h,k[:,[5,6,3,4]]],
                  loo=np.c_[h,k[:,[7,8,3,4]]],impact=np.c_[h,k[:,[7,8,3,4,9,10,13,14]]],five=k[:,:5])
    return features,y,g,role,i,j


def predict(x,t,tr,val):
    a=x[tr];mu=a.mean(0);sd=np.maximum(a.std(0),1.e-5);h=np.c_[np.ones(len(x)),((x-mu)/sd).clip(-5,5)]
    design=h[tr];beta=np.zeros(design.shape[1]);c=t[tr].astype(float);beta[0]=dec.logit((c.sum()+1)/(len(c)+2))
    reg=np.eye(len(beta))*32.;reg[0,0]=.001
    for _ in range(40):
        p=dec.sigmoid(design@beta);delta=np.linalg.solve((design.T*(p*(1-p)))@design+reg,design.T@(p-c)+reg@beta)
        beta-=delta
        if np.linalg.norm(delta)<1.e-9:break
    check(np.isfinite(beta).all() and np.linalg.norm(delta)<1.e-6,'Verifier fit')
    return dec.sigmoid(h[val]@beta)


def auc(y,p):
    pos=p[y];neg=np.sort(p[~y]);check(len(pos)*len(neg)>0,'AUC undefined')
    return float((np.searchsorted(neg,pos,side='left')+np.searchsorted(neg,pos,side='right')).mean()/(2*len(neg)))


def paired(y,g,p,q):
    # Swap both arms on every event of a source together, preserving dependence across sides.
    keys,index=np.unique(g,return_inverse=True);rng=np.random.default_rng(22174);obs=auc(y,p)-auc(y,q);n=0
    for _ in range(1999):
        take=rng.integers(0,2,len(keys))[index.reshape(-1)].astype(bool)
        gap=auc(y,np.where(take,q,p))-auc(y,np.where(take,p,q));n+=gap>=obs-1.e-12
    return dict(delta=obs,p_one_sided=(1+n)/2000)


def oof(outer,cal):
    a,t,g,r,i,j=table(outer);c,u,h,s,_,_=table(cal);check(not set(g)&set(h),'Source leak')
    keys,ix=np.unique(outer['group'],return_inverse=True);fold=np.random.RandomState(13051).permutation(len(keys))[ix.reshape(-1)][i]%5
    pred={};extra={}
    for k in ARMS:
        x=np.concatenate([a[k],c[k]]);truth=np.r_[t,u];role=np.r_[r,s];f=np.r_[fold,np.full(len(u),-1)];p=np.full(len(x),np.nan)
        for v in [0,1]:
            for test in [0,1,2,3,4,-1]:
                tr=(role==v)&(f>=0)&(f!=test);va=(role==v)&(f==test)
                if va.any():p[va]=predict(x,truth,tr,va)
        check(np.isfinite(p).all(),'Missing OOF');pred[k]=p[:len(t)];extra[k]=p[len(t):]
    def report(y,g,role,arms):
        out={}
        for label,mask in [('all',np.ones(len(y),bool)),('support',role==0),('restriction',role==1)]:
            yy=y[mask];row=dict(n=len(yy),positives=int(yy.sum()),groups=len(set(g[mask])))
            if len(np.unique(yy))==2:
                row.update({k:dict(auc=auc(yy,p[mask]),ap=ap(yy,p[mask]),brier=float(np.mean((yy-p[mask])**2))) for k,p in arms.items()})
                if label=='all':row['full_vs_wrong']=paired(yy,g[mask],arms['full'][mask],arms['wrong'][mask])
            out[label]=row
        return out
    return report(t,g,r,pred),report(u,h,s,extra)


def why(a):
    z=a['live'];b=a['early'];y=a['y'];t=a['stats'];p=a['prob'];cut=dec.logit(a['tau'])
    live=z[:,2:4]>=cut[2:4];early=b[:,2:4]>=cut[2:4];target=y[:,2:4];s=y[:,13:19].reshape(-1,2,3).any(-1);r=y[:,19:25].reshape(-1,2,3).any(-1)
    mask=dict(support=s&~r,both=s&r,restriction=r&~s,silent=~(s|r));res={}
    for k,m in mask.items():
        fp=m&live&~target;fn=m&~live&target;wrong=fp|fn
        res[k]=dict(n=int(m.sum()),pos=int(target[m].sum()),fp=int(fp.sum()),fn=int(fn.sum()),
                    new_error=int((wrong&(early==target)).sum()),repaired=int((m&~wrong&(early!=target)).sum()),
                    both_wrong=int((wrong&(early!=target)).sum()))
        if k in ('support','restriction','both'):
            j=19 if k=='restriction' else 13;q=p[:,j-4:j-1+3].reshape(-1,2,3);labels=y[:,j:j+6].reshape(-1,2,3)
            raw=(q>.3)&labels;bit=(z[:,j:j+6]>=cut[j:j+6]).reshape(-1,2,3)&labels
            res[k].update(true_trigger=int((wrong&raw.any(-1)).sum()),true_reason_reported=int((wrong&bit.any(-1)).sum()))
    for name,start in [('support',9),('restriction',15)]:
        keep=p[:,start:start+6]>.3;stats=t[:,start:start+6][keep];labels=y[:,start+4:start+10][keep]
        for key,v in [('positive',labels),('negative',~labels)]:
            if not v.any():continue
            val=stats[v];res[name+'_'+key]=dict(n=len(val),cov=float(val[:,0].mean()),loo_cov=float(val[:,7].mean()),
                abs_direct=float(abs(val[:,9]).mean()),abs_query=float(abs(val[:,10]).mean()),
                signed_positive=float((val[:,11]>0).mean()),mean_signed=float(val[:,11].mean()))
    check(sum(res[k]['n'] for k in mask)==len(y)*2,'Status accounting');return res


def run(data,root):
    outer=load(data,root,'outer');cal=load(data,root,'cal');a,c=oof(outer,cal);s=a['all']
    passed=s['full']['auc']-s['scores']['auc']>=.015 and s['full_vs_wrong']['p_one_sided']<.05
    result=dict(id=ID,primary='full vs scores; full vs wrong',outer=a,cal=c,diagnostic=dict(outer=why(outer),cal=why(cal)),
                passed=passed,source=audit.sha(root/'COMPLETE.json'),code=audit.sha(Path(__file__)),
                scope='Predicting annotations when the original raw probability exceeds 0.30; not spatial validity, not a deployment gain.')
    print('GROUND',s,c['all'],result['diagnostic'],passed);audit.save(root/'verified.json',result)


if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('--data',type=Path,required=True);data=arg.parse_args().data
    run(data,data/'ci33_ground01')
