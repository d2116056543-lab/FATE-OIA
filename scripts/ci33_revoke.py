"""Cross-fitted rollback of a harmful within-network refinement. Never a 2-model vote."""
import argparse
from pathlib import Path
import numpy as np
from ci33_addr_verify import RUN, checked, audit, count, dec, axis, check, score, test_delta


PLAN=dict(seed=13051,folds=5,threshold=.58,ridge=32.,primary='joint',trigger='stage disagreement',
          controls=['margin','geometry','wrong_owner','predicate','first'],uses_development=False)


def features(rows,spec,z,tau):
    left=slice(2,4);cut=dec.logit(tau)[left];v=rows['views'].astype(float);f=rows['field'].astype(float)
    first=axis.read(f[:,0],f[:,1],spec)[:,left];last=z[:,left]
    def restore(x):return .75*x[:,0]+.25*x[:,1,::-1]
    gd=restore(rows['geometry'][:,:,2:4].astype(float));role=restore(rows['role'].astype(float))
    side=np.where(first>=cut,1.,-1.);gap=first-last
    flip=lambda x:abs(x[:,0,2:4]-x[:,1,3:1:-1])
    old=np.stack((abs(first-cut),abs(last-cut),side,flip(f),flip(v)),2)
    # Positive votes face the direction of the proposed rollback; consistency and coverage
    # are kept separate so high concentration alone cannot impersonate a supporting predicate.
    s,r=np.split(role,2,2);strong,weak=[np.where(side[:,:,None]>0,i,j) for i,j in ((s,r),(r,s))]
    pred=np.stack([strong[:,:,0]-weak[:,:,0],strong[:,:,2]-weak[:,:,2],strong[:,:,3]-weak[:,:,3],
                   strong[:,:,0]*strong[:,:,2]-weak[:,:,0]*weak[:,:,2],np.minimum(s[:,:,0],r[:,:,0]),
                   abs(role[:,:,2]-role[:,:,6]),(s[:,:,2]+r[:,:,2])*.5],2)
    # Swap role ownership but preserve the original proposed direction, not the other side's direction.
    wrong=pred[:,::-1].copy();wrong[:,:,:4]*=(side*side[:,::-1])[:,:,None]
    change=((first>=cut)!=(last>=cut))
    return first,change,dict(margin=old,geometry=np.dstack((old,gd)),predicate=np.dstack((old,pred)),
                           joint=np.dstack((old,gd,pred)),wrong_owner=np.dstack((old,gd,wrong)))


def probability(x,y,train):
    xx=x[train];t=y[train].astype(float);check(len(xx)>100 and 0<t.mean()<1,'Disagreement support')
    h=np.dstack((np.ones_like(y,float),np.clip((x-xx.mean(0))/np.maximum(xx.std(0),1.e-4),-4,4)))
    a=h[train];b=np.zeros(a.shape[1]);reg=PLAN['ridge']*np.eye(len(b));reg[0,0]=0.
    for _ in range(32):
        p=dec.sigmoid(a@b);step=np.linalg.solve((a.T*(p*(1-p)))@a+reg,a.T@(p-t)+reg@b);b-=step
        if np.linalg.norm(step)<1.e-9:break
    check(np.isfinite(b).all() and np.linalg.norm(step)<1.e-6,'Bad fit')
    return dec.sigmoid(h@b),b


def evaluate(rows,spec,z,y,g,tau):
    early,change,arms=features(rows,spec,z,tau);cut=dec.logit(tau);b=z>=cut;ok=(early>=cut[2:4])==y[:,2:4]
    keys,idx=np.unique(g,return_inverse=True);folds=np.random.RandomState(PLAN['seed']).permutation(len(keys))[idx.reshape(-1)]%5
    alts={};details={};cv={}
    for name,x in arms.items():
        prob=np.full_like(early,np.nan);params=[]
        for i in range(5):
            tr=folds!=i;check(not set(g[tr])&set(g[~tr]),'Overlap')
            p,beta=probability(x,ok,tr[:,None]&change);prob[~tr]=p[~tr];params.append(beta.tolist())
        check(np.isfinite(prob).all(),'Unfilled fold')
        m=change&(prob>=PLAN['threshold']);out=z.copy();out[:,2:4]=np.where(m,early,z[:,2:4]);alts[name]=out
        win=ok[change];pred=prob[change];order=np.array_split(np.argsort(pred),5)
        details[name]=dict(logloss=float(-np.log(np.where(win,pred,1-pred)).mean()),
                           brier=float(np.mean((pred-win)**2)),fifths=[float(win[ix].mean()) for ix in order],
                           net_folds=[int((m[v]&ok[v]).sum()-(m[v]&~ok[v]).sum()) for v in (folds==i for i in range(5))])
        cv[name]=params
    alts['first']=z.copy();alts['first'][:,2:4]=early
    stats=score(z,alts,y,g,tau);primary=alts['joint']
    for k,s in stats['scores'].items():
        row=details.setdefault(k,{})
        row.update(f1=s['f1'],ci=s['delta_ci'][0],fixed=s['corrected'][0],harm=s['harmed'][0],
                   equal=s['per_label']['equal_tp'][2:4],volume=s['decomposition']['rate'][0],rank=s['decomposition']['rank'][0])
        print(k,{key:v for key,v in row.items() if key not in ('fifths','volume','rank','ci')})
    pairs={k:test_delta(y,primary,b,q,g) for k,q in dict(original=z,**alts).items() if k!='joint'}
    p=details['joint'];eligible=bool(p['f1'][0]>stats['baseline']['f1'][0] and sum(p['equal'])>=6 and min(p['equal'])>0 and
        p['fixed']>=.58*max(1,p['fixed']+p['harm']) and p['logloss']<details['margin']['logloss'] and
        all(pairs[k]['tp']>=4 and pairs[k]['p']<.05 for k in ['margin','wrong_owner','geometry']))
    return dict(plan=PLAN,disagree=int(change.sum()),won=int((change&ok).sum()),n=len(y),groups=len(keys),
                baseline=stats['baseline']['f1'],details=details,eligible=eligible,paired=pairs,coefficients=cv)


if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('--data',type=Path,required=True);data=arg.parse_args().data;root=data/RUN
    rows,spec,e,z,y,g,tau,dis=checked(data,root);result=evaluate(rows,spec,z,y,g,tau)
    result.update(source=e['files']['pred.npz'],code=audit.sha(Path(__file__)))
    print('rollback',result['disagree'],result['won'],result['eligible']);audit.save(root/'revoke.json',result)
