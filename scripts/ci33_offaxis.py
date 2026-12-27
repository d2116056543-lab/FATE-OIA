"""Are there actionable bits outside the assigned predicate group? Train-side screen only."""
import argparse
from pathlib import Path
import numpy as np
import ci30_audit as audit
import ci30_predicate as dec
import ci33_conditional as cond
from ci33_moments import SETS
from ci33_verify import score
from ci33_veto import load_pilot

SEED = 626131
ARMS = ('other', 'own', 'wrong_image', 'other_oracle')


def residual(x, r, fit):
    # Regression and scale use the training fold only. No test moments or gate tuning.
    x = (x-x[fit].mean(0))/x[fit].std(0).clip(.05)
    x = np.c_[np.ones(len(x)), x.clip(-5.,5.)]
    prior = np.eye(x.shape[1])*2.; prior[0,0]=0.
    coef = np.linalg.solve(x[fit].T@x[fit]+prior,x[fit].T@r[fit])
    rem = r-x@coef
    rem = (rem/rem[fit].std(0).clip(.05)).clip(-4.,4.)
    return rem


def update(x, z, y, tr):
    # Fixed offset logistic likelihood. Prior RMS of the added logit is .35
    # under standardized uncorrelated features; no class bias or temperature.
    xtr=x[tr]; prior=np.eye(x.shape[1])*x.shape[1]/.35**2
    b=np.zeros(x.shape[1]); ztr=z[tr]
    for _ in range(30):
        p=dec.sigmoid(ztr+xtr@b)
        h=(xtr.T*(p*(1-p)))@xtr+prior
        step=np.linalg.solve(h,xtr.T@(p-y[tr])+prior@b)
        b-=step
        if np.linalg.norm(step)<1.e-8:break
    audit.require(np.linalg.norm(step)<1.e-6 and np.isfinite(b).all(),'Nonconvergence')
    return x@b


def fit_fold(raw, final, y, g, fit, test, rng):
    # Auxiliary oracle deliberately changes only non-owner reason inputs, never the
    # action labels. It is not a deployable method or a bound for a general model.
    audit.require(not set(g[fit])&set(g[test]) and np.array_equal(fit,~test),'Source leakage')
    r=dec.sigmoid(raw[:,4:]); a=final[:,:4].clip(-6.,6.)
    x=np.c_[a,dec.sigmoid(a),abs(a),raw[:,:4]-final[:,:4]]
    out={k:np.zeros((test.sum(),4)) for k in ARMS}
    for j,*ids in SETS:
        own=np.array(ids)-4; other=np.setdiff1d(np.arange(21),own)
        base=np.c_[x,r[:,own]]
        r_other=residual(base,r[:,other],fit)
        r_own=residual(x,r[:,own],fit)
        for key,reg in [('own',r_own),('other',r_other),('other_oracle',residual(base,y[:,other+4].astype(float),fit))]:
            out[key][:,j]=update(reg,final[:,j],y[:,j],fit)[test]
        # Within narrow action-rank blocks, scramble only the extra correction.
        order=np.argsort(a[test,j],kind='stable'); groups=g[test]
        for block in np.array_split(order,max(1,len(order)//32)):
            _, inverse=np.unique(groups[block],return_inverse=True);inverse=inverse.reshape(-1)
            perm=block[np.lexsort((rng.random(len(block)),inverse))]
            shift=int(np.bincount(inverse).max())
            audit.require(2*shift<=len(block),'No source derangement possible')
            donor=np.roll(perm,shift)
            audit.require((groups[perm]!=groups[donor]).all(),'Matched-control reuse')
            out['wrong_image'][perm,j]=out['other'][donor,j]
    return out


def verify(data):
    (_,raw,final,_),y,g,n,tau=load_pilot(data)
    _,_,_,_,names=cond.load(data,'outer');np.testing.assert_array_equal(n,names)
    tau=np.asarray(tau);before=final>=dec.logit(tau)
    groups,ix=np.unique(g,return_inverse=True)
    rng=np.random.default_rng(SEED);fold=rng.permutation(len(groups))[ix.reshape(-1)]%5
    scored={k:final.copy() for k in ARMS}; folds=[]
    for i in range(5):
        test=fold==i; tr=~test
        d=fit_fold(raw,final,y,g,tr,test,rng)
        # Equal score mass and donors, but broken conditional identity.
        np.testing.assert_array_equal(np.sort(d['other'],0),np.sort(d['wrong_image'],0))
        for k,u in d.items():scored[k][test,:4]+=u
        s=dec.sigmoid(scored['other'][test])
        comp=audit.evaluate(y[test],s>=tau,s,before[test])
        base=audit.evaluate(y[test],before[test],dec.sigmoid(final[test]),before[test])
        folds.append(dict(n=int(test.sum()),delta=float(comp['f1'][0]-base['f1'][0]),equal_tp=comp['equal_tp'][0]))
    for z in scored.values():np.testing.assert_array_equal(z[:,4:],final[:,4:])
    result=score(final,scored,y,g,tau);stats=result['scores'];b=result['baseline']['f1'];s=stats['other']
    gates=dict(gain=s['f1'][0]>=b[0]+.002,micro=s['f1'][1]>=b[1],rank=s['equal_tp'][0]>0,
               controls=s['f1'][0]>max(stats[k]['f1'][0] for k in ('own','wrong_image')),
               folds=sum(f['delta']>0 for f in folds)>=3)
    result.update(n=len(n),groups=len(groups),folds=folds,gates=gates,advance=bool(all(gates.values())),
                  evidence='exploratory train-side cross-fit; other_oracle consumes true reasons; not deployable',
                  source=audit.sha(data/'ci29_ci33fine01'/'pred.npz'),code=audit.sha(Path(__file__)))
    print('baseline',b,'folds',folds,'gates',gates)
    for k,v in stats.items():print(k,v['f1'],v['equal_tp'],v['corrected'],v['harmed'],v['delta_ci'][0])
    audit.save(data/'ci33_offaxis_screen.json',result)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);verify(**vars(p.parse_args()))
