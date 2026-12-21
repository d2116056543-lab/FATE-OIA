"""Decompose signed intervention effects by control identity and actual overlap."""
import argparse
import json
from pathlib import Path
import numpy as np

from ci26_joint_progress import read


def make(x):
    j = x['action_id']
    q = x['wrong_action_id']
    target = x['attempt']['target']
    logits = x['action_logits']
    if j==q or target not in (0,1) or not x['attempt']['valid']:
        raise RuntimeError('Bad intervention')
    def drop(k):
        return np.subtract(logits['base'],logits[k])
    values = []
    for k in ('selected','control','wrong_action','wrong_probe'):
        d = drop(k)
        focal = (2*target-1)*d[j]
        if not np.isclose(x[k+'_drop'],focal,rtol=1.e-5,atol=1.e-6):
            raise ValueError('Signed focal drop mismatch')
        values.append(focal)
    # Distinguish any response from the response specific to the intervened class.
    own = drop('selected')-drop('control')
    others = np.delete(own,j)
    magnitude = abs(own[j])-abs(others).mean()
    return [j,target,*x['overlaps'],*(values[0]-v for v in values[1:]),magnitude]


def estimate(rows,groups,seed):
    if not len(rows):
        return dict(n=0)
    _,inv = np.unique(groups,return_inverse=True)
    tab = np.zeros((int(inv.max())+1,5))
    np.add.at(tab,inv,np.column_stack([np.ones(len(rows)),rows[:,4:]]))
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(32):
        w = rng.integers(len(tab),size=(64,len(tab)))
        z = tab[w].sum(1)
        samples.append(z[:,1:]/z[:,:1])
    return dict(n=len(rows),sources=len(tab),mean_overlap=rows[:,2:4].mean(0).tolist(),
                mean=rows[:,4:].mean(0).tolist(),win=(rows[:,4:]>0).mean(0).tolist(),
                ties=(rows[:,4:]==0).mean(0).tolist(),
                interval975=np.quantile(np.concatenate(samples),[.0125,.9875],axis=0).tolist())


def analyze(path,through):
    events,digest = read(path)
    if events[0]['steps']!=537 or events[0]['train']!=16082:
        raise ValueError('Wrong training stream')
    completed = [v['epoch'] for v in events if v['event']=='coverage_verified' and v['epoch']<=through]
    if completed!=list(range(1,through+1)):
        raise ValueError('Incomplete epochs')
    cases = [x for v in events if v['event']=='cf' and v['update']<=through*537 for x in v['cases']]
    rows = np.asarray([make(x) for x in cases])
    epochs = np.array([1+(x['attempt']['update']-1)//537 for x in cases])
    groups = np.array([Path(x['file_name']).stem.split('_')[0] for x in cases])
    def stratify(use):
        def select(flag):
            return estimate(rows[use&flag],groups[use&flag],24137)
        out = dict(all=select(use),target0=select(rows[:,1]==0),target1=select(rows[:,1]==1))
        for i,key in enumerate(('action','probe')):
            v = rows[:,2+i]
            for suffix,mask in [('low',v<.25),('mid',(v>=.25)&(v<.75)),('high',v>=.75)]:
                out[key+'_'+suffix] = select(mask)
        return out
    result = {key:stratify(flag) for key,flag in [('all',epochs>0),('last',epochs==through),('avg_window',(epochs>=4)&(epochs<=8))]}
    for k,r in result['avg_window'].items():
        if r['n']:
            print(k,r['n'],np.round(r['mean_overlap'],3),np.round(r['mean'],5),np.round(r['win'],3))
    return dict(source=digest,through=through,identity=events[0]['identity'],data=result,
                overlap=['action','probe'],columns=['own_vs_control','own_vs_other_action','own_vs_other_probe',
                'absolute_focal_effect_minus_average_absolute_nonfocal_effect'],
                scope='Historical training branch, signed by true target. Source-cluster resampling, training '
                      'observations only. Overlap is selected-area fraction. Alternate masks are not known '
                      'irrelevant. Differences across groups need not be causal. Not complete-policy outcomes.')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('trace',type=Path)
    p.add_argument('through',type=int)
    p.add_argument('out',type=Path)
    args = p.parse_args()
    result = analyze(args.trace,args.through)
    with args.out.open('x',encoding='utf8') as f:
        json.dump(result,f,indent=2,allow_nan=False)
