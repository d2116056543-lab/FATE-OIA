"""Measure the difference between true bilateral structure and accessible single-head signal."""
import argparse
from pathlib import Path
import numpy as np
from ci33_veto import load_pilot,SETS,population,dec,audit,score,regress,probability
from ci33_pair_audit import concordance


def table(y):
    role=np.stack([y[:,i:i+3].any(1) for i in (13,16,19,22)],axis=1)
    return np.bincount((role@[1,2,4,8])*4+y[:,2:4]@[1,2],minlength=64).reshape(16,4)


def design(a,r,p):
    # Share coefficients across both directions. No intercept or cutoff search on the held-out fold.
    def state(u):
        s=1-(1-u[:,:3]).prod(1);l=1-(1-u[:,3:]).prod(1)
        return np.stack([(1-s)*(1-l),s*(1-l),l*(1-s),s*l],axis=1)
    self,other=state(r),state(p)
    interactions=(self[:,:,None]*other[:,None,:]).reshape(len(r),16)
    return np.column_stack([a,r,p,interactions])


def crossfit(y,g,raw,z,tau):
    roles=[ids for j,*ids in SETS[2:]]
    a=dec.sigmoid(raw);features=[];oracle=[]
    for i in range(2):
        local=np.column_stack([z[:,2+i],z[:,3-i],z[:,:2],np.full(len(y),i)])
        features.append(design(local,a[:,roles[i]],a[:,roles[1-i]]))
        oracle.append(design(local,y[:,roles[i]].astype(float),y[:,roles[1-i]].astype(float)))
    x=np.stack(features,axis=1);truth=np.stack(oracle,axis=1)
    labels,groups=np.unique(g,return_inverse=True)
    fold=np.random.RandomState(13051).permutation(len(labels))[groups.reshape(-1)]%5
    keys=['actions','own','opposite','joint','shuffled','oracle_own','oracle_both']
    pred={k:z.copy() for k in keys};pred['base']=z
    for i in range(5):
        val=fold==i;fit=~val
        assert not set(g[val])&set(g[fit])
        rng=np.random.RandomState(352800+i);wrong=x.copy()
        for mask in (fit,val):
            ix=np.flatnonzero(mask)
            for _ in range(100):
                ix2=rng.permutation(ix)
                if (g[ix]!=g[ix2]).all():break
            assert (g[ix]!=g[ix2]).all()
            for j in range(2):
                wrong[ix,j]=design(x[ix,j,:5],x[ix,j,5:11],x[ix2,j,11:17])
        for k,h in zip(keys,[x[:,:,:5],x[:,:,:11],x[:,:,:17],x,wrong,truth[:,:,:11],truth]):
            record=regress(h[fit].reshape(-1,h.shape[-1]),y[fit,2:4].astype(float).ravel())
            pred[k][val,2:4]=dec.logit(probability(h[val],record))
    result=score(z,pred,y,g,np.asarray(tau),4000)
    by_side={}
    for j,*rs in SETS[2:]:
        empty=~y[:,rs].any(1);oth=~y[:,roles[3-j]].any(1)
        for tag,mask in [('unreported',empty),('both',empty&oth),('one',empty&~oth),('reported',~empty)]:
            by_side[str(j)+'_'+tag]={k:concordance(v[:,j],y[:,j],g,mask) for k,v in pred.items()}
    return result,by_side


def run(data):
    (_,raw,z,_),y,g,n,tau=load_pilot(data);train=population(data,'outer')
    result,rows=crossfit(y,g,raw,z,tau);scores=result['scores']
    for k,v in scores.items():
        print(k,round(v['f1'][0],6),v['equal_tp'][0],np.round([rows[str(i)+'_unreported'][k]['rate'] for i in (2,3)],5))
    check=dict(rank=scores['joint']['equal_tp'][0]>=8,
               improves=all(scores['joint']['f1'][0]>scores[k]['f1'][0] and
                            scores['joint']['equal_tp'][0]>scores[k]['equal_tp'][0] for k in ['base','actions','own','shuffled']),
               subgroup=all(rows[str(i)+'_unreported']['joint']['rate']>rows[str(i)+'_unreported']['own']['rate'] for i in (2,3)))
    result.update(conditional=rows,fit_table=table(train).tolist(),outer_table=table(y).tolist(),n=len(y),groups=len(set(g)),
                  gates=check,admit=all(check.values()),uses_test=False,scope='pilot-only five-fold diagnostic; oracle inputs not deployable',
                  code=audit.sha(Path(__file__)),input=audit.sha(data/'ci29_ci33fine01'/'pred.npz'))
    audit.save(data/'ci33_bilateral.json',result);print(check)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',required=True,type=Path);run(ap.parse_args().data)
