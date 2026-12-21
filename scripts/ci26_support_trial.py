"""Measure sparse grounding at its actual pre-entmax logits on a frozen RGB snapshot."""
import argparse
import random
from pathlib import Path

import torch

from ci26_transport import snapshot
from fate_oia.engine.ci26_base import atomic, file_sha256, loader, replay
from fate_oia.engine.ci26_learn import reader_splits
from fate_oia.losses.aie_losses import predicate_map_loss
from fate_oia.models.ci26_sparse import exact_spatial


def fy15(z,p,target,mask):
    # Danskin gradient: do not differentiate the maximizing sparse distribution twice.
    p = p.detach().to(z)
    target = target.detach().to(z)
    mass = target.sum(-1,keepdim=True)
    t = target/mass.clamp_min(1.e-8)
    valid = mask*(mass.squeeze(-1)>0)
    raw = ((p-t)*z+4./3.*(t.pow(1.5)-p.pow(1.5))).sum(-1)
    return (raw*valid).sum()/valid.sum().clamp_min(1.)


def measurements(z,p,st):
    target = st['predicate_map_target']
    valid = st['predicate_map_mask'].bool()
    if (valid & (target.sum(-1)<=0)).any():
        raise ValueError('A supervised map has no mass')
    t = target/target.sum(-1,keepdim=True).clamp_min(1.e-8)
    n = valid.sum().clamp_min(1.)
    u = z.detach().requires_grad_()
    q = exact_spatial(u)
    if not torch.equal(q,p):
        raise AssertionError('Grounding replay does not reproduce the deployed attention')
    old = torch.autograd.grad(predicate_map_loss(q,target,valid.float()),u)[0]*n
    new = torch.autograd.grad(fy15(u,q,target,valid.float()),u)[0]*n
    torch.testing.assert_close(new,(p-t)*valid[...,None],atol=2.e-6,rtol=2.e-5)
    if not torch.isfinite(old).all() or not torch.isfinite(new).all():
        raise ValueError('Nonfinite map gradient')
    off = (p==0)&(t>0)
    peak = p.argmax(-1,keepdim=True)
    fg = t>0
    metrics = dict(mapped=valid,full_miss=~((p>0)&fg).any(-1),
                   target_outside=(t*off).sum(-1),foreground_mass=(p*fg).sum(-1),
                   peak_hit=fg.gather(-1,peak).squeeze(-1),area=fg.float().mean(-1),
                   support=(p>0).sum(-1),old_attract=(t*off*(old<0)).sum(-1),
                   fy_attract=(t*off*(new<0)).sum(-1),old_norm=old.norm(dim=-1),
                   fy_norm=new.norm(dim=-1),weak_old=old.norm(dim=-1)<1.e-5)
    stats = {k:(v.double()*valid).sum(0) for k,v in metrics.items()}
    pos = st['predicate_target']>0
    neg = st['predicate_counter_mask']>0
    stats.update(positive=pos.sum(0),negative=neg.sum(0),both=(pos&neg).sum(0))
    return stats


def summarize(t,names):
    def reduce(ids):
        n = int(t['mapped'][ids].sum())
        return {k:int(v[ids].sum()) if k in ('positive','negative','both','mapped','full_miss')
                else float(v[ids].sum())/n if n else None for k,v in t.items()}
    return dict(total=reduce(slice(None)),per_predicate={name:reduce(i) for i,name in enumerate(names)})


def run(root,dest,tag,count,batch):
    if dest.exists() or root.resolve() in dest.resolve().parents or not 0<count<=4019 or batch<1:
        raise ValueError('Fresh diagnostic path and valid sample required')
    m,sha,cfg,ds,splits,net,_ = snapshot(root,tag)
    head = net.foundation.predicate_head
    if head.spatial_distribution is not exact_spatial:
        raise ValueError('Unexpected sparse distribution')
    builder = replay.AIEStructuredEvidenceBuilder(cfg['primary']['scene_predicates'],cfg['data']['bdd100k_root'])
    if builder.names!=head.names:
        raise ValueError('Predicate order changed')
    roles = reader_splits(ds,splits,m['config']['repair'])
    ids = random.Random(m['seed']+923).sample(roles['route'],count)
    names,rows,sources = [],{},{}
    saved = []
    def tap(z,dim):
        saved.append(z.detach())
        return exact_spatial(z,dim)
    head.spatial_distribution = tap
    try:
        for cpu in loader(ds,ids,cfg,batch,0,m['seed']):
            st = builder.build(cpu['file_name'],device=torch.device('cuda'))
            for k,v in st['source_counts'].items():
                sources[k] = sources.get(k,0)+v
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                out = net(cpu['image'].cuda(),action_scale=1.,reason_scale=.6)
            z, = saved
            saved.clear()
            stats = measurements(z,out['predicate_attention'],st)
            for k,v in stats.items():
                rows[k] = rows.get(k,0)+v
            del out,st,z,stats
            names.extend(cpu['file_name'])
            if len(names)%150==0 or len(names)==count:
                print('MAP',len(names),count,torch.cuda.max_memory_reserved()//2**20,flush=True)
    finally:
        head.spatial_distribution = exact_spatial
    if names!=[ds.samples[i].file_name for i in ids]:
        raise AssertionError('Image order changed')
    summary = summarize({k:v.cpu() for k,v in rows.items()},head.names)
    print('SUMMARY',summary['total'],sources,flush=True)
    atomic(dest,dict(base=sha,identity=m['identity'],tag=tag,script=file_sha256(Path(__file__)),
                     names=names,source_counts=sources,summary=summary,
                     scope='Frozen training RGB; conditional on existing weak maps. Direct spatial loss '
                           'gradient at each pre-entmax score only. Not a statement about all coupled '
                           'weight updates, actual decision changes, or the test split.'))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('tag')
    p.add_argument('--count',type=int,default=1500)
    p.add_argument('--batch',type=int,default=6)
    run(**vars(p.parse_args()))
