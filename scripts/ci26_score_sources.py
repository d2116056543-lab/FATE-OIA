"""Paired post-hoc attribution of initial F1 to scores and cuts, never fit a test cut."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from ci26_epoch_pairs import KEYS, verify


def ap(y,p):
    if not y.any():
        return None
    order = np.argsort(-p,kind='stable')
    end = np.flatnonzero(np.r_[np.diff(p[order])!=0,True])
    positives = y[order].cumsum()[end]
    return float(np.dot(np.diff(np.r_[0,positives]),positives/(end+1))/positives[-1])


def ratio(num,den):
    result = []
    for sl in (slice(4),slice(4,None)):
        n,d = num[...,sl],den[...,sl]
        result.extend([(n/np.maximum(1,d)).mean(-1),n.sum(-1)/np.maximum(1,d.sum(-1))])
    return np.stack(result,-1)


def measure(y,b):
    return ratio(2*(y&b).sum(0),y.sum(0)+b.sum(0))


def effects(y,p,q,u,v):
    a,b,c,d = (measure(y,prob>=cut) for prob in (p,q) for cut in (u,v))
    # Average both replacement orders. Probabilities include the action combo calibrator.
    score = .5*((c-a)+(d-b))
    cut = .5*((b-a)+(d-c))
    np.testing.assert_allclose(score+cut,d-a,atol=1.e-13,rtol=0)
    return dict(old=a,old_newcut=b,new_oldcut=c,new=d,score=score,cut=cut,delta=d-a)


def source_ci(y,a,b,groups,reps,seed):
    sources,index = np.unique(groups,return_inverse=True)
    n = len(sources)
    tab = np.zeros((n,100),dtype=np.float32)
    np.add.at(tab,index.reshape(-1),np.hstack([v for pred in (a,b) for v in (2*(y&pred),y.astype(int)+pred)]))
    rng = np.random.default_rng(seed)
    diff = []
    for start in range(0,reps,128):
        w = rng.multinomial(n,np.full(n,1/n),size=min(reps-start,128)).astype(np.float32)
        an,ad,bn,bd = np.split((w@tab).astype(float),4,axis=1)
        diff.append(ratio(bn,bd)-ratio(an,ad))
    return np.quantile(np.concatenate(diff),[.0125,.9875],axis=0)


def read(path):
    meta = json.loads(path.with_suffix('.json').read_bytes())
    with np.load(path.with_suffix('.npz'),allow_pickle=False) as packed:
        data = dict(packed)
    verified = verify(meta,data)
    if verified['endpoint']!='initial' or data['spent'].any() or not np.array_equal(data['orig'],data['p']):
        raise ValueError('Expected a no-read preliminary score')
    def maps(scores):
        per = [ap(t,v) for t,v in zip(data['y'].T,scores.T)]
        if None in per:
            raise ValueError('Cannot compare macro AP with missing labels')
        return [float(np.mean(per[:4])),float(np.mean(per[4:]))]
    verified['map'] = maps(data['p'])
    np.testing.assert_allclose(verified['map'],[meta['Act_mAP'],meta['Exp_mAP']],rtol=0,atol=1.e-10)
    verified['raw_map'] = maps(data['z'])
    verified['sha256'] = hashlib.sha256(path.with_suffix('.npz').read_bytes()).hexdigest()
    return verified,data


def run(ref,run,dest):
    old,a = read(ref)
    new,b = read(run)
    if old['tag']!=new['tag'] or any(not np.array_equal(a[k],b[k]) for k in ('names','y')):
        raise ValueError('Unmatched test rows or training age')
    g = [Path(v).stem.split('_')[0] for v in a['names']]
    delta = effects(a['y'],a['p'],b['p'],a['tau'],b['tau'])
    out = dict(reference=old,current=new,order=KEYS,groups=len(set(g)),reps=5000,seed=24251,
               interval975=source_ci(a['y'],a['b'],b['b'],g,5000,24251).tolist(),
               effects={k:v.tolist() for k,v in delta.items()},
               scope='Same epoch, source-paired test development. Scores include action calibration. '
                     'raw_map uses unflipped original logits. No new cuts fitted. Intervals marginal, '
                     'not adjusted for epoch/model selection, fixed runs only.')
    with dest.open('x',encoding='utf8') as f:
        json.dump(out,f,allow_nan=False,indent=2)
    print(new['tag'],out['groups'],'score',delta['score'].round(6),'cut',delta['cut'].round(6))
    print('map/raw_map',*(np.subtract(new[k],old[k]).round(6) for k in ('map','raw_map')))
    print(np.round(out['interval975'],6))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for key in ('ref','run','dest'):
        parser.add_argument(key,type=Path)
    run(**vars(parser.parse_args()))
