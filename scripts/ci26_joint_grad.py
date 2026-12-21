"""Separate actual weighted acquisition gradients from Replay on unmodified RGB batches."""
import argparse
import random
from pathlib import Path

import numpy as np
import torch

from ci26_transport import snapshot
from fate_oia.engine.ci26_base import atomic, digest_state, file_sha256, loader, move, replay, task_state, truth
from fate_oia.engine.ci26_joint import train_observation


def select(net):
    groups = {}
    for key,w in net.named_parameters():
        if not w.requires_grad:
            continue
        if key.startswith('foundation.trunk.acquisition.'):
            part = 'reader'
        elif key.startswith('foundation.trunk.'):
            part = 'trunk'
        elif key.startswith('foundation.predicate_head.'):
            part = 'predicate'
        elif key.startswith('foundation.'):
            part = 'other_primary'
        elif key.startswith('action_evidence.layer_projections.'):
            part = 'local_projection'
        else:
            part = key.split('.')[0]
        groups.setdefault(part,[]).append(w)
    return groups


def collect(net,batch,cfg,builder,grammar,groups,turn,weight):
    structured = builder.build(batch['file_name'],device=torch.device('cuda'))
    net.action_evidence.ci26_trace = True
    try:
        with torch.autocast('cuda',dtype=torch.bfloat16):
            out = net(batch['image'],action_scale=1.,reason_scale=.6)
            replay.attach_grammar_masks(out,net)
            base = replay.compute_losses(out,batch,structured,cfg,grammar,None,1.,0.)[0]
    finally:
        net.action_evidence.ci26_trace = False
    joint = train_observation(net,out,truth(batch),cfg,turn)[0]*weight
    flat = [p for vec in groups.values() for p in vec]
    a = torch.autograd.grad(base,flat,retain_graph=True,allow_unused=True)
    b = torch.autograd.grad(joint,flat,allow_unused=True)
    pos, result = 0, {}
    for key,params in groups.items():
        pair = []
        for grad in (a,b):
            pairs = zip(grad[pos:pos+len(params)],params)
            pair.append(torch.cat([(torch.zeros_like(p) if v is None else v).flatten() for v,p in pairs]))
        result[key] = torch.stack(pair)
        pos += len(params)
    return result


def moments(v):
    a,b = v.unbind()
    return torch.stack((a@a,b@b,a@b))


def summarize(rows):
    x,y,xy = rows.sum(0)
    both = (rows[:,:2]>0).all(-1)
    return dict(main=float(x**.5),weighted_joint=float(y**.5),
                ratio=float((y/x)**.5) if x else None,cosine=float(xy/(x*y)**.5) if x*y else None,
                parallel_fraction=float(xy/x) if x else None,
                negative=int((rows[:,2]<0).sum()),both=int(both.sum()))


def run(root,dest,tag,count,batch):
    if dest.exists() or root.resolve() in dest.resolve().parents or not 0<count<=16082 or 30%batch or count%30:
        raise ValueError('Fresh destination and whole effective batches required')
    m,sha,cfg,ds,splits,net,_ = snapshot(root,tag)
    replay.build_optimizer(net,cfg)
    net.train()
    net.foundation.dino.eval()
    groups = select(net)
    initial = digest_state(task_state(net))
    builder = replay.AIEStructuredEvidenceBuilder(cfg['primary']['scene_predicates'],cfg['data']['bdd100k_root'])
    grammar = replay.ACPRReasonGrammar(cfg['primary']['reason_grammar'])
    ids = random.Random(m['seed']+128).sample(splits['B'],count)
    weight = m['config']['joint_evidence']
    rows,names = [],[]
    parts = 30//batch
    owners = ('trunk','predicate','other_primary','reader')
    for j,cpu in enumerate(loader(ds,ids,cfg,batch,0,m['seed'])):
        pair = collect(net,move(cpu),cfg,builder,grammar,groups,j//parts+j%parts,weight)
        names.extend(cpu['file_name'])
        if j%parts==0:
            total = pair
        else:
            for k in total:
                total[k].add_(pair[k])
        del pair
        if (j+1)%parts:
            continue
        sums = {k:moments(v/parts) for k,v in total.items()}
        sums['primary'] = sum(sums[k] for k in owners)
        sums['shared_primary'] = sum(sums[k] for k in owners[:-1])
        rows.append({k:v.cpu().double().numpy() for k,v in sums.items()})
        del sums,total
        print('GRAD',len(names),count,torch.cuda.max_memory_reserved()//2**20,flush=True)
    if names != [ds.samples[i].file_name for i in ids] or initial!=digest_state(task_state(net)):
        raise ValueError('Weights or input changed')
    tab = {k:np.stack([r[k] for r in rows]) for k in rows[0]}
    if any(not np.isfinite(v).all() for v in tab.values()):
        raise ValueError('Nonfinite gradient')
    stats = {k:summarize(v) for k,v in tab.items()}
    if stats['reader']['main'] or not stats['reader']['weighted_joint'] or stats['reason_private']['weighted_joint']:
        raise ValueError('Unexpected cross-branch gradient')
    cap = cfg['training']['primary_grad_cap']
    main,joint,dot = tab['primary'].T
    fraction = (np.minimum(1,cap/np.sqrt((main+joint+2*dot).clip(min=1.e-20))) /
                np.minimum(1,cap/np.sqrt(main.clip(min=1.e-20))))
    stats['primary']['relative_clip'] = float(fraction.mean())
    print(stats,flush=True)
    atomic(dest,dict(base=sha,tag=tag,identity=m['identity'],script=file_sha256(Path(__file__)),
                     micro=batch,n=count,steps=count//30,weight=weight,stats=stats,names=names,
                     rows={k:v.tolist() for k,v in tab.items()},
                     scope='Training RGB, frozen snapshot; gradient measurement before clipping, not '
                           'Adam updates. No rank memory or CF events. Full scale action and reason. '
                           'Ratio of norms and cosine pooled over equal-size effective batches.'))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('tag')
    p.add_argument('--count',type=int,default=300)
    p.add_argument('--batch',type=int,default=3)
    run(**vars(p.parse_args()))
