"""Training-side audit: decompose addressing, representation and layer alignment at the same cost."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from fate_oia.engine.ci26_base import atomic, file_sha256, loader, object_sha256, prefix, replay, truth
from fate_oia.engine.ci26_bench import setup
from fate_oia.engine.ci26_deploy import views
from fate_oia.engine.ci26_infer import restore
from fate_oia.engine.ci26_strength import moments, fit, apply, compare
from fate_oia.models.ci26_policy import start, margin
from fate_oia.models.ci26_scene import coarse, refine


def features(s,policy,attention):
    st = start(s)
    reader = policy.reader
    ins = policy.menu(s,st,0)
    cells = ins['centers'][:,::4]
    label_map = coarse(attention)
    a = label_map.argmax(-1)
    b = torch.where(a==cells[...,1],cells[...,0],cells[...,1])
    targeted = torch.stack((a,b),-1)
    if not (targeted[...,0]!=targeted[...,1]).all():
        raise ValueError('Repeated pole')
    locations = dict(original=reader.center[cells],targeted=reader.center[targeted],
                     refined=refine(attention,targeted,reader),shifted=reader.center[(targeted+53)%144])
    n = len(a)
    rows = torch.arange(n, device=a.device)[:,None,None,None,None]
    layers = torch.arange(3,device=a.device)[None,None,None,:,None]
    features = dict(nodes=s['nodes'],logits=st['z'].clamp(-8,8)[:,None].expand(-1,25,-1))
    for name,centers in locations.items():
        ids = centers[...,None,None]+reader.offset
        raw = s['raw'][rows,layers,ids].float().mean(-2)
        avg = F.layer_norm(raw,(384,))
        diff = avg[:,:,0]-avg[:,:,1]
        features[name+'_raw_cross_layer'] = diff[:,:,2]-diff[:,:,0]
        features[name+'_raw_final'] = diff[:,:,2]
        if name in ('original','refined'):
            conditioned = s['detail'][rows,layers,ids].float().mean(-2)
            gap = conditioned[:,:,0]-conditioned[:,:,1]
            features[name+'_conditioned'] = gap[:,:,2]-gap[:,:,0]
            features[name+'_raw_level'] = avg[:,:,0,2]
    return features,margin(s,st),dict(block_changed=(a!=cells[...,0]),
            peak_refined=(locations['refined'][...,0]!=locations['targeted'][...,0]),
            covered=(label_map.gather(2,cells)[...,0]>0))


@torch.inference_mode()
def run(source,dest):
    if dest.exists() or source.resolve() in dest.resolve().parents:
        raise ValueError('Use a new report outside the original experiment')
    opt = replay.load_config('configs/vetra_ci26.yaml')
    cfg,ds,_,splits,_ = setup(opt)
    model,policy,dep = restore(source/'deployment.pth')
    captured = []
    def grab(module,inputs,out):
        captured.append(out['label_attention'].float())
    hook = model.foundation.trunk.register_forward_hook(grab)
    ids=splits['base_only']
    hold = {prefix(ds.samples[i].file_name) for i in ids if int(object_sha256(['probe9',prefix(ds.samples[i].file_name)])[:8],16)%3==0}
    train = [i for i in ids if prefix(ds.samples[i].file_name) not in hold]
    val = [i for i in ids if prefix(ds.samples[i].file_name) in hold]
    if len(set(train+val))!=len(ids) or set(train+val)!=set(ids):
        raise ValueError('Source split mismatch')
    stats,results,geo = {},[],[]
    for is_fit,ix in [(True,train),(False,val)]:
        names=[]
        for t,cpu in enumerate(loader(ds,ix,cfg,15,6,opt['seeds'][0])):
            captured.clear()
            s = views(model,dict(image=cpu['image'].cuda()),dep,True)
            if len(captured)!=2:
                raise ValueError('Missing original or flipped label prior')
            x,m,g = features(s,policy,captured[-1])
            y,p = truth(cpu).cuda(),s['p0']
            if is_fit:
                for k,v in x.items():
                    gram=moments(v,y-p)
                    if k in stats:
                        stats[k].add_(gram)
                    else:
                        stats[k]=gram
            else:
                results.append({k:v.cpu().numpy() for k,v in dict(y=y,p=p,m=m,**{
                    k:apply(v,params[k]) for k,v in x.items()}).items()})
                geo.append({k:v.cpu().numpy() for k,v in g.items()})
            names.extend(cpu['file_name'])
            del s,x
            if (t+1)%50==0:
                print('SPATIAL',is_fit,len(names),flush=True)
        if names!=[ds.samples[i].file_name for i in ix]:
            raise ValueError('Training image membership changed')
        if is_fit:
            params = {k:fit(v) for k,v in stats.items()}
            stats.clear()
    hook.remove()
    data = {k:np.concatenate([r[k] for r in results]) for k in results[0]}
    report=compare(data.pop('y'),data.pop('p'),data.pop('m'),data,np.asarray([prefix(f) for f in names]))
    for name,sl in [('action',slice(4)),('reason',slice(4,25))]:
        report[name]['geometry']={k:float(np.concatenate([r[k] for r in geo])[:,sl].mean()) for k in geo[0]}
    report.update(fit=len(train),hold=len(val),hold_groups=len(hold),frozen_base_seen_both=True,
        split_sha=object_sha256([train,val]),checkpoint=file_sha256(source/'deployment.pth'))
    atomic(dest,report)
    print('SPATIAL_DONE',len(train),len(val),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('dest',type=Path)
    opt=parser.parse_args()
    run(opt.source,opt.dest)
