"""Compare nominated addresses across frozen predictor and online writer stages."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load_sites(root, names, tag, epoch):
    pos = {name:i for i,name in enumerate(names)}
    if len(pos)!=len(names):
        raise ValueError('Repeated image')
    sites = np.full((len(names),100,2),-1,dtype=np.int16)
    for f in sorted((root/'exposure'/tag).glob('%02d_*.npz'%epoch)):
        with np.load(f,allow_pickle=False) as z:
            if not (z['index']==np.arange(100)).all():
                raise ValueError('Candidate order changed')
            ix = [pos[s] for s in z['names']]
            if len(set(ix))!=len(ix) or np.any(sites[ix]!=-1):
                raise ValueError('Duplicate observation')
            sites[ix] = z['sites']
    if np.any((sites<0)|(sites>=3600)):
        raise ValueError('Incomplete or invalid address record')
    return sites


def movement(a,b):
    if a.shape!=b.shape or a.ndim!=3 or a.shape[1:]!=(100,2):
        raise ValueError('Mismatched address tables')
    out = {}
    for task,sl in [('action',slice(0,16)),('reason',slice(16,100))]:
        row = {}
        for i,role in enumerate(('guided_layer','guided_spatial','visual_layer','visual_spatial')):
            x,y = [v[:,sl][:,i::4] for v in (a,b)]
            blocks = lambda z: (z//80//5)*16+z%80//5
            changed = (x!=y)
            row[role] = dict(n=int(x.shape[0]*x.shape[1]),moved=float(changed.any(2).mean()),
                support=float(changed[:,:,0].mean()),counter=float(changed[:,:,1].mean()),
                different_blocks=float((blocks(x)!=blocks(y)).any(2).mean()))
        out[task] = row
    return out


def inspect(root,epoch):
    # The first read has no random upstream history. It is the only valid paired stage here.
    events = [json.loads(x) for x in (root/'events.jsonl').read_text(encoding='utf8').splitlines()]
    stages = [('read1_predict',1),('read1_proposal',epoch)]
    if not all(any(x['event']=='stage_summary' and x['stage']==s and x['epoch']==e for x in events)
               for s,e in stages):
        raise ValueError('Both epochs must have completed')
    names = json.loads((root/'reader_split.json').read_bytes())['names']['proposal']
    a,b = [load_sites(root,names,*stage) for stage in stages]
    result = dict(epoch=epoch,images=len(names),train=movement(a,b),
                  scope='same image and menu index; online addresses, not a causal effect')
    paths = [root/'test'/('%s_%02d.npz'%(s,e)) for s,e in stages]
    if all(p.exists() for p in paths):
        with np.load(paths[0],allow_pickle=False) as x, np.load(paths[1],allow_pickle=False) as y:
            if not all(np.array_equal(x[key],y[key]) for key in ('names','probe_index','orig','tau','y')):
                raise ValueError('Probe identity changed')
            q = x['probe_index']
            result['test_probe'] = {}
            for task,filter_ in [('action',q<16),('reason',q>=16)]:
                for role,i in [('guided_layer',0),('guided_spatial',1),('visual_layer',2),('visual_spatial',3)]:
                    mask = filter_ & (q%4==i)
                    if mask.any():
                        result['test_probe'][task+'_'+role] = dict(n=int(mask.sum()),
                            predictor_mse=float(x['probe_mse'][mask].mean()),writer_mse=float(y['probe_mse'][mask].mean()))
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('epoch',type=int)
    parser.add_argument('dest',type=Path)
    args = parser.parse_args()
    if args.root.resolve() in args.dest.resolve().parents:
        raise ValueError('Report must be separate from run')
    report = inspect(args.root,args.epoch)
    with args.dest.open('x',encoding='utf8') as fp:
        json.dump(report,fp,indent=2,allow_nan=False)
    print('DRIFT',report['images'],report['train']['action']['guided_layer'],flush=True)
