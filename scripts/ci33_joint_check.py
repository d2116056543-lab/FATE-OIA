"""Exploratory co-deployment check: one fine-grid head, two views, one 25-bit readout."""
import argparse
from pathlib import Path
import numpy as np
import ci30_audit as audit
import ci30_predicate as dec
import ci33_axis as axis
import ci33_conditional as cond
from ci33_moments import grammar,population
from ci33_strata import same_side
from ci33_witness_verify import archive,score


def run(data):
    x,meta,y,g,n=cond.load(data,'outer');tau=np.asarray(meta['tau']);obs=cond.observe(x,meta)
    _,old,_,_=archive(data/'ci29_ci33dual01',y,n,tau)
    root=data/'ci29_ci33fine01';m,z,q,_=archive(root,y,n,tau)
    spec=dict(groups=grammar(population(data,'outer'))[:2],mirror=.25,edges=q['edges'].tolist(),
              prior=q['prior'].tolist(),reflect=dec.PI.tolist(),tau=tau.tolist())
    final=axis.read(q['paired_native'],q['paired_flip'],spec)
    np.testing.assert_allclose(final[:,:4],z['paired_both'][:,:4],atol=1.e-5,rtol=0)
    np.testing.assert_array_equal(dec.sigmoid(final[:,:4])>=tau[:4],dec.sigmoid(z['paired_both'][:,:4])>=tau[:4])
    idx=np.random.default_rng(8419).permutation(len(y));out=np.empty_like(final)
    for i in np.array_split(idx,11):out[i]=axis.read(q['paired_native'][i],q['paired_flip'][i],spec)
    np.testing.assert_allclose(out,final,rtol=0,atol=2.e-12)
    np.testing.assert_array_equal(dec.sigmoid(out)>=tau,dec.sigmoid(final)>=tau)
    refs=dict(parent=obs['q'],signed=old['signed'],dual=old['dual'],plain=z['plain_both'],wrong=z['wrong_both'],
              fine=z['fine_both'],paired=z['paired'],messages=z['paired_both'])
    results={}
    for k,p in refs.items():
        tests=score(p,{'final':final},y,g,tau);s=tests['scores']['final'];b=tests['baseline']
        results[k]=dict(base=b['f1'],delta=np.subtract(s['f1'],b['f1']).tolist(),ci=s['delta_ci'],
                        equal_tp=s['equal_tp'],corrected=s['corrected'],harmed=s['harmed'],
                        ap=np.subtract(s['mAP'],b['mAP']).tolist())
        print(k,np.round(results[k]['delta'],6),s['equal_tp'],np.round(s['delta_ci'][0],6))
    margin={k:v[:,2:4]-dec.logit(tau[2:4]) for k,v in dict(refs,final=final).items()}
    near=same_side(y,g,margin['parent'],margin)
    rec=dict(f1=s['f1'],ap=s['mAP'],n=len(y),bits=y.size,model=m['identity'],n_models=1,views=2,comparisons=results,
             independent_test=False,post_selection=True,near=near,spec=spec,hash=audit.sha(root/'pred.npz'))
    print('Joint',s['f1'],s['mAP'],near['all']['rates']['final']);audit.save(root/'joint_replay.json',rec)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);run(ap.parse_args().data)
