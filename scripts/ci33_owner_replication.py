"""Replicate the owner residual positive control before looking at its full-run effect."""
import argparse
from pathlib import Path
import numpy as np
from ci33_offaxis import SEED, SETS, dec, cond, audit, score, load_pilot, residual, update
from ci33_axis import read, export
from ci33_moments import population


def design(raw, final):
    a=final[:,:4].clip(-6.,6.)
    return np.c_[a,dec.sigmoid(a),abs(a),raw[:,:4]-final[:,:4]],dec.sigmoid(raw[:,4:])


def adjustment(raw, final, y_fit, fit, test, flip=False):
    x,r=design(raw,final);out=np.zeros((test.sum(),4))
    for j,*ids in SETS:
        if flip:ids=SETS[[1,0,3,2][j]][1:]
        phi=residual(x,r[:,np.array(ids)-4],fit)
        out[:,j]=update(phi,final[:,j],y_fit[:,j],fit)[test]
    return out


def run(data):
    (_,raw,final,_),y,g,n,tau=load_pilot(data)
    x,m,t,h,names=cond.load(data,'outer');tau=np.asarray(tau)
    for a,b in ((t,y),(h,g),(names,n)):np.testing.assert_array_equal(a,b)
    old=dec.signed_readout(x['z'],x['flip'],m['edges'],m['prior'],mode='mirror_only')
    prev=read(x['z'],x['flip'],export(population(data,'outer'),m))
    groups,ix=np.unique(g,return_inverse=True)
    f=np.random.default_rng(SEED).permutation(len(groups))[ix.reshape(-1)]%5
    results={}; checks={}
    for key,source,base,target,output in [('CI33',raw,final,raw,final),('SplitRead',old,prev,old,prev),
                                          ('paired_to_parent',raw,final,old,prev),('parent_to_paired',old,prev,raw,final)]:
        rows={'assigned':output.copy(),'wrong':output.copy()}; fold=[]
        for i in range(5):
            tr=f!=i;te=~tr
            # Apply train-fold projections to held-out images of the target model.
            q=np.where(tr[:,None],source,target);v=np.where(tr[:,None],base,output)
            for k in rows:
                delta=adjustment(q,v,y,tr,te,k=='wrong')
                rows[k][te,:4]+=delta
            b=output[te]>=dec.logit(tau);z=rows['assigned'][te]
            fold.append(float(audit.evaluate(y[te],z>=dec.logit(tau),dec.sigmoid(z),b)['f1'][0]-
                              audit.evaluate(y[te],b,dec.sigmoid(output[te]),b)['f1'][0]))
        r=score(output,rows,y,g,tau);r['fold_delta']=fold
        s=r['scores']['assigned']; other=r['scores']['wrong'];b=r['baseline']
        checks[key]=bool(s['f1'][0]>b['f1'][0] and s['f1'][1]>=b['f1'][1] and
                         s['f1'][0]>other['f1'][0] and s['equal_tp'][0]>0 and sum(v>0 for v in fold)>=3)
        print(key,'base',b['f1'][0],'correct',s['f1'][:2],'wrong',other['f1'][0],
              'tp',s['equal_tp'][0],'ci',s['delta_ci'][0],'positive folds',sum(v>0 for v in fold))
        results[key]=r
    import json
    ref=json.loads((data/'ci33_offaxis_screen.json').read_bytes())['scores']['own']
    assert ref==results['CI33']['scores']['assigned']
    print('TRANSFER',checks)
    audit.save(data/'ci33_owner_replication.json',dict(results=results,checks=checks,eligible=all(checks.values()),
               code=audit.sha(Path(__file__)),prior=audit.sha(data/'ci33_offaxis_screen.json'),
               n=len(y),groups=len(groups),uses_development=False,independent_test=False))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);run(**vars(ap.parse_args()))
