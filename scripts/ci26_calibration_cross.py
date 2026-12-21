"""Separate score-frame drift, common suppression and visual discrimination on RGB training rows."""
import argparse
import hashlib
import io
import json
import random
from pathlib import Path

import numpy as np
import torch

from fate_oia.engine.ci26_base import (atomic, file_sha256, loader, make_base, object_sha256,
                                      prefix, restore_task, seed_all, truth)
from fate_oia.engine.ci26_bench import setup
from fate_oia.engine.ci26_deploy import device_copy, views
from fate_oia.models.ci26_policy import start
from ci26_joint_check import guided, moved, observe


def proposals(policy,s):
    st = start(s)
    ins = guided(policy,s,st,0)
    alt = moved(policy,s,st,ins)
    real = observe(policy,s,st,0,ins)
    wrong = observe(policy,s,st,0,alt)
    sham = observe(policy,s,st,0,ins,wrong['values'])
    v = {name:obs['proposal'].diagonal(dim1=1,dim2=2) for name,obs in [('real',real),('sham',sham)]}
    v.update(z=st['z'],tau=s['tau'].expand_as(st['z']),p=st['p'],sites=ins['sites'])
    return {k:x.detach().double().cpu().numpy() for k,x in v.items()}


def other_fold_means(d,fold):
    if not fold.any() or fold.all():
        raise ValueError('Both source folds required')
    return np.where(fold[:,None],d[~fold].mean(0),d[fold].mean(0))


def locked_pairs(margin,g,fold,width=.10):
    # Adjacency and pairing depend on class, side, margin and source, never on truth.
    pairs = []
    for j in range(margin.shape[1]):
        ix = np.lexsort((margin[:,j],fold))
        i = 0
        while i+1<len(ix):
            a,b = ix[i:i+2]
            u,v = margin[a,j],margin[b,j]
            if fold[a]==fold[b] and g[a]!=g[b] and v-u<=width and (u>=0)==(v>=0):
                pairs.append((a,b,j))
                i += 2
            else:
                i += 1
    return np.asarray(pairs,dtype=int).reshape(-1,3).T


def direction(y,d,pairs):
    a,b,j = pairs
    different = y[a,j]!=y[b,j]
    gap = ((2*y[a,j].astype(float)-1)*(d[a,j]-d[b,j]))[different]
    return dict(pairs=int(len(j)),informative=int(len(gap)),
                win=float(((gap>0)+.5*(gap==0)).mean()) if len(gap) else None,
                gap=float(gap.mean()) if len(gap) else None)


def stats(y,z,p,tau,d,pairs):
    before = p>=tau
    after = z+d>=np.log(tau/(1-tau))
    after = np.where(d==0,before,after)
    change = before!=after
    right = after==y
    gains = np.logaddexp(0,z)-np.logaddexp(0,z+d)+y*d
    if not np.isfinite(gains).all():
        raise ValueError('Nonfinite loss difference')
    def mean(mask):
        return float(gains[mask].mean()) if mask.any() else None
    return dict(gain=float(gains.mean()),positive_gain=mean(y),negative_gain=mean(~y),
                miss_gain=mean(y&~before),false_alarm_gain=mean(~y&before),
                positive_shift=float((d>0).mean()),negative_shift=float((d<0).mean()),
                mean_shift=float(d.mean()),mean_abs=float(np.abs(d).mean()),
                additions_good=int((change&after&right).sum()),additions_bad=int((change&after&~right).sum()),
                removals_good=int((change&~after&right).sum()),removals_bad=int((change&~after&~right).sum()),
                pair=direction(y,d,pairs))


def audit(tables,y,sources):
    out = {}
    fold = np.asarray([hashlib.sha256(s.encode()).digest()[0]%2==0 for s in sources])
    for task,sl in [('act',slice(4)),('exp',slice(4,None))]:
        observed = y[:,sl].astype(bool)
        report = {}
        for frame,f in tables.items():
            z,p,tau = (f[k][:,sl] for k in ('z','p','tau'))
            pairs = locked_pairs(z-np.log(tau/(1-tau)),sources,fold)
            for name,t in tables.items():
                real,sham = t['real'][:,sl],t['sham'][:,sl]
                avg = other_fold_means(real,fold)
                arms = dict(real=real,sham=sham,mean_only=avg,centered=real-avg,contrast=real-sham)
                report[frame+'_frame_'+name+'_query'] = {k:stats(observed,z,p,tau,v,pairs) for k,v in arms.items()}
                checks = report[frame+'_frame_'+name+'_query']
                if checks['mean_only']['pair']['win'] not in (None,.5):
                    raise AssertionError('A common control sorted within-fold pairs')
        raw = report['raw_frame_raw_query']['real']['gain']
        crossed = report['deployed_frame_raw_query']['real']['gain']
        deployed = report['deployed_frame_deployed_query']['real']['gain']
        other = report['raw_frame_deployed_query']['real']['gain']
        change = deployed-raw
        frame = .5*((crossed-raw)+(deployed-other))
        query = .5*((other-raw)+(deployed-crossed))
        if abs(frame+query-change)>1e-10:
            raise ValueError('Frame decomposition failed')
        report['drift'] = dict(total=change,score_frame=frame,query=query,
            moved=float((tables['raw']['sites'][:,sl]!=tables['deployed']['sites'][:,sl]).any(-1).mean()))
        out[task] = report
    return out


@torch.no_grad()
def run(root,dest,count,batch,tag):
    if dest.exists() or root.resolve() in dest.resolve().parents or count<2 or count>16082:
        raise ValueError('Use fresh report outside run')
    m = json.loads((root/'manifest.json').read_bytes())
    if m['smoke'] or not m['config'].get('joint_evidence') or m['task_init']!='random':
        raise ValueError('Not the official joint run')
    raw = (root/'best_base.pth').read_bytes()
    ck = torch.load(io.BytesIO(raw),map_location='cpu',weights_only=False)
    if ck['score']['tag']!=tag or ck['identity']!=m['identity']:
        raise ValueError('Wrong checkpoint')
    seed_all(m['seed'])
    cfg,ds,_,splits,split = setup(m['config'])
    if object_sha256(split)!=m['split_sha']:
        raise RuntimeError('Changed split')
    net = make_base(cfg,m['config'])
    restore_task(net,ck['model'])
    net.eval().requires_grad_(False)
    policy = net.foundation.trunk.acquisition
    dep = device_copy(ck['dep'])
    ids = random.Random(m['seed']).sample(splits['B'],count)
    names,targets,parts = [],[],{'raw':[],'deployed':[]}
    for cpu in loader(ds,ids,cfg,batch,0,m['seed']):
        s = views(net,dict(image=cpu['image'].cuda()),dep,True)
        tau = s['original'].new_tensor([.5]*4+cfg['stage_c']['reason_threshold_prior'])
        pre = dict(s,p0=s['original'].sigmoid(),tau=tau)
        parts['raw'].append(proposals(policy,pre))
        parts['deployed'].append(proposals(policy,s))
        names.extend(cpu['file_name'])
        targets.append(truth(cpu).bool().numpy())
        del s,pre
        if len(names)%192==0 or len(names)==count:
            print('CROSS',len(names),count,torch.cuda.max_memory_reserved()//2**20,flush=True)
    if names!=[ds.samples[i].file_name for i in ids] or len(set(names))!=count:
        raise ValueError('Wrong image order')
    g = np.asarray([prefix(v) for v in names])
    tables = {k:{f:np.concatenate([row[f] for row in rows]) for f in rows[0]} for k,rows in parts.items()}
    result = audit(tables,np.concatenate(targets),g)
    for task,r in result.items():
        print(task,r['drift'])
        for name,x in r['deployed_frame_deployed_query'].items():
            print(name,round(x['gain'],6),x['additions_good'],x['additions_bad'],x['removals_good'],x['removals_bad'],x['pair'])
    atomic(dest,dict(identity=m['identity'],base=hashlib.sha256(raw).hexdigest(),tag=tag,
             script=file_sha256(Path(__file__)),helper=file_sha256(Path(__file__).with_name('ci26_joint_check.py')),
             names=names,sources=int(len(set(g))),result=result,scope='Training sample only. Before authorization. '
             '25 fixed guided questions; raw means evaluation-scale logits without probability calibration. '
             'Mean control uses the other source fold. Pairing is within fold. A class offset is not image-specific. '
             'Contrast and centered shifts are explanatory controls, not deployed candidates.'))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('tag')
    p.add_argument('--count',type=int,default=768)
    p.add_argument('--batch',type=int,default=3)
    run(**vars(p.parse_args()))
