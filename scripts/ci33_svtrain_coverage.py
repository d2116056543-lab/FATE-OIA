"""Exactly replay positives and within/between-image supervision opportunities for all active batches."""
import argparse
import json
from pathlib import Path
import numpy as np
from ci33_mid_probe import prepare, shuffled
from ci33_svtrain_verify import ID, RARE, OWNER, read, audit, check, digest, dec


def opportunities(y, groups):
    r = y[:,4:]
    ids = np.asarray(OWNER)
    action = y[:,ids]
    other = groups[:,None]!=groups[None,:]
    cross = r[:,None,:] & ~r[None,:,:] & (action[:,None,:]==action[None,:,:]) & other[:,:,None]
    polar = np.arange(21)<15
    sibling = (ids[:,None]==ids)&(polar[:,None]==polar)
    within = r[:,:,None] & ~r[:,None,:] & sibling
    seen = (r[:,:,None] & sibling).any(1)
    return dict(positive=r.sum(0), cross=cross.sum((0,1)), within=within.sum((0,2)),
                within_negative=within.sum((0,1)), exposed=seen.sum(0),
                new_positive=(within.any(2) & ~cross.any(1)).sum(0),
                positive_no_sibling=(r & ~within.any(2)).sum(0))


def run(data):
    root=data/'ci29_ci33svtrain01'
    m=read(root/'manifest.json')
    check(m['identity']==ID==digest({k:v for k,v in m.items() if k!='identity'}),'Protocol')
    _,fit,cal,outer,labels,groups=prepare(data)
    check([digest(list(s)) for s in (fit,cal,outer)]==m['split'],'Membership')
    previous=[json.loads(s) for s in (data/'ci29_ci33fine01'/'events.jsonl').read_bytes().splitlines()]
    reference=[r for r in previous if r['event']=='coverage']
    groups=np.unique(groups,return_inverse=True)[1].reshape(-1)
    history=[]; pairs=np.zeros(21,dtype=int); joint=np.zeros((21,21),dtype=int)
    for e in range(2,5):
        order=shuffled(fit,m['seed']+e)
        check(digest(order)==reference[e-1]['order'],'Batch order')
        for pos in range(0,len(order),30):
            ix=order[pos:pos+30]; y=labels[ix].astype(bool)
            y=np.concatenate([y,y[:,dec.PI]])
            row=opportunities(y,np.tile(groups[ix],2))
            history.append(row); pairs+=row['cross']
            joint+=y[:,4:].astype(int).T@(~y[:,4:]).astype(int)
        np.testing.assert_array_equal(pairs,reference[e-1]['pairs'][4:])
    check(len(history)==1167,'Step count')
    mat={k:np.stack([s[k] for s in history]) for k in history[0]}
    for step,fn in [(390,'gradients.json'),(584,'alignment.json')]:
        if not (root/fn).exists():continue
        r=read(root/fn)['svcc']
        np.testing.assert_array_equal(mat['within'][step-390],r['per_reason'])
        check(r['active']==mat['exposed'][step-390].sum(),'BCE mask')
    zero={k:(v==0).sum(0).tolist() for k,v in mat.items()}
    total={k:v.sum(0).tolist() for k,v in mat.items()}
    pos=mat['positive']>0
    old=mat['cross']>0; new=mat['within']>0
    check(not ((old|new)&~pos).any(),'Manufactured positive')
    # What fraction of sibling decisions can be answered with a fixed prior ranking only?
    ix=np.asarray(OWNER); pol=np.arange(21)<15
    mask=(ix[:,None]==ix)&(pol[:,None]==pol)
    freq=np.asarray(total['positive'])
    diff=np.sign(freq[:,None]-freq)
    scores=(1+diff)/2.
    w=joint*mask
    np.testing.assert_array_equal(w.sum(1),total['within'])
    return dict(identity=ID,epochs=[2,3,4],steps=len(history),columns=list(range(4,25)),rare=RARE,
                zero_batches=zero,counts=total,
                gained_steps=(new&~old).sum(0).tolist(),lost_steps=(old&~new).sum(0).tolist(),
                constant_prior_pair_accuracy=float((w*scores).sum()/w.sum()),
                constant_prior_macro=float(((w*scores).sum(1)/np.maximum(1,w.sum(1))).mean()),
                pair_counts=w.tolist(),scope='Training-side label opportunities, including each mirror as a view. '
                     'Not counts of independent samples, nor gradient magnitudes. Pair accuracy is unweighted, '
                     'not the optimized objective. Statistics from the planned full order, not proof of completion.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    data=p.parse_args().data
    result=run(data)
    audit.save(data/'ci29_ci33svtrain01'/'coverage_analysis.json',result)
    for j in RARE:
        print(j,*[result['zero_batches'][k][j-4] for k in ('positive','cross','within')],
              result['gained_steps'][j-4],result['lost_steps'][j-4])
    print('extra, lost',sum(result['gained_steps']),sum(result['lost_steps']))
    print('prior acc',result['constant_prior_pair_accuracy'],result['constant_prior_macro'])
