"""Decide which predicates have a reproducible local component using calibration rows only."""
import argparse
from pathlib import Path
import numpy as np
from ci33_full_verify import RUN, audit, check, cond, read, digest, dec, axis
from ci33_mid_verify import ARMS, ap
from ci33_moments import SETS, population


PLAN=dict(min_conditional=.03,min_local=.02,min_half=.50,overlap_alpha=.05,shrink_count=200,
          min_local_channels=5,seed=807213,replications=4000,views=[.75,.25],modes=['top','global','contrast'])


def correlation(a,b):
    u=a-a.mean(0);v=b-b.mean(0)
    return (u*v).sum(0)/np.maximum(1.e-12,np.linalg.norm(u,axis=0)*np.linalg.norm(v,axis=0))


def bounds(x,g):
    keys,index=np.unique(g,return_inverse=True);index=index.reshape(-1);a=np.zeros((len(keys),x.shape[1]+1))
    np.add.at(a,index,np.c_[np.ones(len(x)),x]);rng=np.random.default_rng(PLAN['seed']);values=[]
    for _ in range(PLAN['replications']//100):
        w=rng.multinomial(len(keys),np.ones(len(keys))/len(keys),size=100)@a
        values.append(w[:,1:]/w[:,:1])
    return np.percentile(np.concatenate(values),100*PLAN['overlap_alpha']/2,axis=0)


def residual_audit(z,y,g,extra):
    # Strong CI33 was trained on these images. This is an in-training diagnostic only.
    keys,index=np.unique(g,return_inverse=True);fold=np.random.RandomState(3241).permutation(len(keys))[index.reshape(-1)]%5
    owner=np.array([next(row[0] for row in SETS if j in row) for j in range(4,25)])
    q=np.column_stack([y[:,:4].astype(float),extra]);res=np.full_like(q,np.nan)
    for i in range(5):
        tr=fold!=i;va=~tr;v=(z-z[tr].mean(0))/np.maximum(.05,z[tr].std(0));h=np.c_[np.ones(len(y)),v]
        reg=np.eye(26)*24;reg[0,0]=0
        model=np.linalg.solve(h[tr].T@h[tr]+reg,h[tr].T@q[tr]);res[va]=q[va]-h[va]@model
    return correlation(res[:,owner],res[:,4:])


def admission(p,halves,overlap,y,g,npos,z):
    check(p.shape==(len(y),5,21) and halves.shape==(len(y),2,3,21),'Shape mismatch')
    aps=np.array([[ap(y[:,4+j],row[:,j]) for j in range(21)] for row in p.transpose(1,0,2)])
    half=correlation(halves[:,0],halves[:,1]);k=np.arange(21)
    best=np.where(aps[0]>=aps[4],0,4);mode=np.where(best==0,0,2);value=aps[best,k];stable=half[mode,k]
    diff=(overlap[:,best,k].astype(float)-overlap[:,1])/48
    lower=bounds(diff,g);advantage=aps[0]-aps[1];specific=value-aps[3]
    s1=advantage>PLAN['min_conditional'];s2=(specific>PLAN['min_local'])&(lower>0);s4=stable>=PLAN['min_half']
    local=s1&s2&s4
    glob=s1&(specific<=0)&(half[1]>=PLAN['min_half'])&(aps[3]>aps[1]+PLAN['min_conditional'])
    which=np.where(glob,3,best);r=np.where(glob,half[1],stable)
    alpha=np.maximum(r,0.)**2*npos/(npos+PLAN['shrink_count']);alpha*=local|glob
    residual=residual_audit(z,y,g,p[:,which,k]);rows=[]
    for j in k:
        rows.append(dict(reason=int(j),output_index=int(j+4),opposite=int(dec.SIDE[j]),positive_fit=int(npos[j]),
             positive_cal=int(y[:,j+4].sum()),ap={name:float(aps[i,j]) for i,name in enumerate(ARMS)},
             half_correlation=half[:,j].tolist(),top_minus_same_action=float(advantage[j]),best_minus_global=float(specific[j]),
             overlap_advantage=float(diff[:,j].mean()),overlap_lower=float(lower[j]),partial_owner_correlation=float(residual[j]),
             arm=ARMS[which[j]],source=int(which[j]),path='spatial' if local[j] else ('image' if glob[j] else 'closed'),
             reliability=float(alpha[j]),passes=[bool(s1[j]),bool(s2[j]),bool(s4[j])]))
    return dict(rows=rows,conditional=np.flatnonzero(s1).tolist(),spatial=np.flatnonzero(local).tolist(),
                image=np.flatnonzero(glob).tolist(),spatial_screen=bool(local.sum()>=PLAN['min_local_channels']),
                note='Calibration screening, not a multiple-testing-adjusted significance claim or a localization label. '
                     'The 25-covariate residual check uses in-training CI33 scores and does not select channels.')


def run(data,root):
    m=read(root/'manifest.json');ident=m['identity'];spec=read(data/RUN/'decoder.json');tail=data/'ci33_tail01'
    check(ident==digest({k:v for k,v in m.items() if k!='identity'}) and m['plan']['arms']==ARMS and
          m['plan']['half_modes']==PLAN['modes'] and m['half_sizes']==[5757,5889],'Unexpected probe')
    check(audit.sha(root/'cal.npz')==read(root/'COMPLETE.json')['files']['cal.npz'],'Unverified calibration')
    _,_,y,g,names=cond.load(data,'cal');npos=population(data,'outer')[:,4:].sum(0)
    def order(f):
        index={n:i for i,n in enumerate(f['names'])};check(len(index)==len(f['names'])==len(names)==1312,'Calibration size')
        return [index[n] for n in names]
    def combine(a):
        return .75*dec.sigmoid(a[...,0,:])+.25*dec.sigmoid(a[...,1,:][...,dec.SIDE])
    with np.load(root/'cal.npz',allow_pickle=False) as f:
        idx=order(f);check(str(f['identity'])==ident,'Wrong probe');p=combine(f['logits'][idx].astype(float))
        halves=combine(f['halves'][idx].astype(float));overlap=f['overlap'][idx];std=f['std'];mu=f['mean']
        check(np.isfinite([std,mu]).all() and std.shape==(5,21) and (std>0).all(),'Invalid channel moments')
    with np.load(tail/'select_partial.npz',allow_pickle=False) as f:
        check(audit.sha(tail/'select_partial.npz')==read(tail/'train_risk_checked.json')['source'],'Original logits drift')
        orig=f['original'][order(f)];z=axis.read(orig[:,0],orig[:,1],spec)
    report=admission(p,halves,overlap,y,g,npos,z)
    report.update(plan=PLAN,code=audit.sha(Path(__file__)),identity=ident,n=len(y),source=audit.sha(root/'cal.npz'),
                  strength_source='calibration activation moments',test_used=False,labels_at_inference=False)
    audit.save(root/'gate.json',report)
    print('CALIBRATION_ONLY',[(k,report[k]) for k in ('conditional','spatial','image','spatial_screen')],flush=True)
    for row in report['rows']:
        print(row['reason'],row['path'],row['arm'],np.round([row[k] for k in ('top_minus_same_action','best_minus_global',
              'overlap_lower','reliability','partial_owner_correlation')],4),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--data',type=Path,required=True);parser.add_argument('--root',type=Path,required=True)
    run(**vars(parser.parse_args()))
