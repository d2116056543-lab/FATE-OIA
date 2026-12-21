"""Check whether the address ranked during learning actually issued the read."""
import argparse
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from fate_oia.engine.ci26_base import atomic, file_sha256, loader, replay, seed_all, truth
from fate_oia.engine.ci26_bench import setup
from fate_oia.engine.ci26_deploy import views
from fate_oia.engine.ci26_infer import restore
from fate_oia.engine.ci26_locus import locations
from fate_oia.models.ci26_policy import choose, start


def question_loss(z, d, y):
    return F.binary_cross_entropy_with_logits(z + torch.diagonal(d,dim1=1,dim2=2), y, reduction='none')


def trace(s, policy, y):
    st = start(s)
    idx = (4*torch.arange(25,device=y.device)).expand(len(y),-1)
    live = choose(policy.menu(s,st,0),idx)
    plain = choose(policy.menu(s,st,0,'no_label_prior'),idx)
    cells = live['centers']
    sites = locations(policy.reader,live)[:,1,:,:,0]
    other = (sites//80//5)*16+sites%80//5
    alt = policy.rebind(s,st,0,dict(live,centers=other,sites=sites))
    if not torch.equal(alt['sites'],sites) or not torch.equal(live['permission'],alt['permission']):
        raise AssertionError('Failed to lock the question')
    def read(ins, values=None):
        return policy.observe(s,st,0,ins,ins['legal'],values=values)
    x,ctrl = read(live),read(alt)
    sham,reverse = read(live,ctrl['values']),read(alt,x['values'])
    def score(obs):
        return question_loss(st['z'],obs['proposal'],y)
    a,b,c,d = [score(obs) for obs in (x,ctrl,sham,reverse)]
    # Difference of two matched experiments, separating the site values from their address code.
    value = .5*((c-a)+(b-d))
    code = .5*((d-a)+(b-c))
    if not torch.allclose(value+code,b-a,atol=1.e-6,rtol=1.e-5):
        raise ValueError('Nonadditive contrast bookkeeping')
    old = (cells[...,0]!=plain['centers'][...,0])
    higher = (live['address_logp'][...,0]<plain['address_logp'][...,0])
    uncertain = (s['p0']>=s['tau'])!=(y>0.5)
    return dict(overridden=old,scored_lower=higher,initial_wrong=uncertain,
                prefer_matched_content=c<a,rank_gain=b-a,locked_gain=c-a,content_effect=value,
                context_effect=code,opposite=((b-a)*(c-a)<0),
                initial_gain=F.binary_cross_entropy_with_logits(st['z'],y,reduction='none')-a)


@torch.no_grad()
def run(root,dest,count=192,batch=3):
    fingerprint = file_sha256(root/'deployment.pth')
    if dest.exists() or root.resolve() in dest.resolve().parents or fingerprint != '489b17ab39a909e9e4ef7c41ebfa42127e77ca5c3d94fa753f1ae7d3dfae356d':
        raise ValueError('Need a new report and formal 9b weights')
    seed_all(20260806)
    cfg,ds,_,splits,_ = setup(replay.load_config('configs/vetra_ci26.yaml'))
    ids = random.Random(20260806).sample(splits['B'],count)
    net,policy,dep = restore(root/'deployment.pth')
    names,rows = [],[]
    for cpu in loader(ds,ids,cfg,batch,0,20260806):
        s = views(net,dict(image=cpu['image'].cuda()),dep,True)
        names.extend(cpu['file_name'])
        row = trace(s,policy,truth(cpu).cuda())
        rows.append({k:v.cpu() for k,v in row.items()})
        del s
        if len(names)%48==0 or len(names)==count:
            print('ADDRESS',len(names),count,torch.cuda.max_memory_reserved()//2**20,flush=True)
    if names!=[ds.samples[i].file_name for i in ids]:
        raise AssertionError('Source order changed')
    stats = {}
    for task,sl in [('action',slice(4)),('reason',slice(4,25))]:
        data = {k:torch.cat([r[k] for r in rows])[:,sl] for k in rows[0]}
        for suffix,mask in [('all',torch.ones_like(data['overridden'])),('wrong',data['initial_wrong'])]:
            if mask.any():
                stats[task+'_'+suffix] = dict(total=int(mask.sum()),**{k:(int(x[mask].sum()) if x.dtype==torch.bool
                      else float(x[mask].double().mean())) for k,x in data.items()})
    atomic(dest,dict(source=fingerprint,names=names,summary=stats,scope='Train RGB; 25 guided layer requests, not a deployed endpoint. Ranking compared against same-row, same-sector displacement, not the training random control.'))
    print('ADDRESS_DONE',stats,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--count',type=int,default=192)
    p.add_argument('--batch',type=int,default=3)
    run(**vars(p.parse_args()))
