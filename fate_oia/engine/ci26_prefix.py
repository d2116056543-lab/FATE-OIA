"""Compare the same two predictions by file-source overlap, without changing the split."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def summarize(y,base,live):
    if not len(y) or y.shape!=base.shape or base.shape!=live.shape or base.shape[1]!=25:
        raise ValueError('Expected non-empty [N,25] tables')
    def split(values):
        return [int(values[:,:4].sum()),int(values[:,4:].sum())]
    def score(bits):
        num,den = 2*(y&bits).sum(0),y.sum(0)+bits.sum(0)
        out = {}
        for name,sl in [('Act',slice(4)),('Exp',slice(4,25))]:
            out[name+'_mF1'] = float((num[sl]/np.maximum(1,den[sl])).mean())
            out[name+'_oF1'] = float(num[sl].sum()/max(1,den[sl].sum()))
        return out
    return dict(n=len(y),truth_count=y.sum(0).tolist(),initial=score(base),policy=score(live),
                original_errors=split(base!=y),corrected=split((base!=y)&(live==y)),
                harmed=split((live!=y)&(base==y)))


def groups(names,train):
    if len(set(train))!=len(train) or len(set(names))!=len(names) or set(train)&set(names):
        raise ValueError('Duplicate file or split overlap')
    source = lambda f: Path(f).stem.split('_')[0]
    seen = set(map(source,train))
    ids = np.array(list(map(source,names)))
    return ids,np.array([i in seen for i in ids])


def run(split,reference,archive):
    cfg = json.loads(split.read_bytes())
    train = cfg['train']['B']['names']
    with np.load(reference,allow_pickle=False) as ref, np.load(archive,allow_pickle=False) as obs:
        for k in ('orig','y','tau','names'):
            if not np.array_equal(ref[k],obs[k]):
                raise ValueError('Reference mismatch: '+k)
        names = obs['names'].tolist()
        if hashlib.sha256(json.dumps(names,sort_keys=True).encode()).hexdigest()!=cfg['test_names_hash']:
            raise ValueError('Changed image order or membership')
        if len(train)!=16082 or len(names)!=4572 or not np.isfinite(obs['p']).all():
            raise ValueError('Incomplete full split')
        ids,related = groups(names,train)
        if len(set(ids[related]))!=cfg['official_prefix_overlap']:
            raise ValueError('Unexpected source count')
        y,base,live = obs['y'].astype(bool),obs['orig']>=obs['tau'],obs['p']>=obs['tau']
    result = {name:dict(sources=len(set(ids[m])),**summarize(y[m],base[m],live[m]))
              for name,m in [('all',np.ones_like(related)),('same_prefix',related),('new_prefix',~related)]}
    result.update(archive_sha=hashlib.sha256(archive.read_bytes()).hexdigest(),
        scope='Descriptive official test subgroups. A shared filename stem is not an exact image duplicate. '
              'Test selection and subgroup composition preclude independent generalization claims.')
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for name in ('split','reference','archive','dest'):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    report = run(args.split,args.reference,args.archive)
    with args.dest.open('x',encoding='utf8') as f:
        json.dump(report,f,indent=2,allow_nan=False)
    for key in ('all','same_prefix','new_prefix'):
        row = report[key]
        print(key,row['n'],row['sources'],row['initial'],row['policy'],row['corrected'],row['harmed'])
