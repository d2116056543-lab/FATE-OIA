"""Same frozen reader and protected Q/V bank as ci28_static, change ONLY the training objective."""
import argparse
import importlib.util
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from fate_oia.engine.ci26_base import (OrderedImages, atomic, digest_state, file_sha256, load,
    log, make_base, object_sha256, restore_task, seed_all, truth, task_state)
from fate_oia.engine.ci26_deploy import device_copy
from fate_oia.engine.ci27_data import data, load_plan
from fate_oia.engine.train_ci26 import source_id, shuffled, check_batch_names
from fate_oia.engine.train_ci27_screen import checked_heads


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def pair_cost(z, base, y):
    # Pair part is invariant to a per-column shift. A trust term anchors absolute scores.
    valid = (y[:,None,:] > .5) & (y[None,:,:] < .5)
    n = valid.sum((0,1))
    pair = (F.softplus(z[None,:,:] - z[:,None,:])*valid).sum((0,1))/n.clamp_min(1)
    hold = .5*(z-base.detach()).square().mean(0)
    def part(j):
        return pair[j].sum()/(n[j]>0).sum().clamp_min(1) + hold[j].mean()
    return part(slice(4)),part(slice(4,25)),n


def run(root,resume,smoke,source):
    static=Path('../ci28_static01')
    ref=json.loads((static/'manifest.json').read_bytes())
    done=json.loads((static/'COMPLETE.json').read_bytes())
    key0=ref.pop('identity')
    need(key0==done['identity']==object_sha256(ref) and not done['smoke'] and not done['test'] and
         ref['script']==file_sha256(source) and ref['source']==source_id(), 'Static identity')
    module=importlib.util.spec_from_file_location('ci28_static_control',source)
    core=importlib.util.module_from_spec(module)
    module.loader.exec_module(core)
    scan=Path('../ci27_scan01/data.json')
    score=Path('../ci28_scores01')
    archive=score/'outer.npz'
    need(ref['scan']==file_sha256(scan) and file_sha256(archive)==json.loads((score/'COMPLETE.json').read_bytes())['files']['outer'], 'RGB archive')
    cfg,opt,ds,_=data()
    groups,split=load_plan(scan,ds)
    heads,prev=checked_heads(Path('../ci27_screen01'),scan,groups,split,False)
    h=heads[4]
    dep=load(Path('../ci27_reader01/calibration_4.pth'))['dep']
    need(prev['identity']==ref['primary'] and digest_state(h['task'])==ref['task'] and
         dep['hash']==ref['decoder']==digest_state({k:v for k,v in dep.items() if k!='hash'}),'Changed task')
    fit=sorted(set(h['fit'])-set(h['calibration']))
    seed=ref['seed']
    order=shuffled(fit,seed)
    need(ref['order']==object_sha256(order) and len(order)==11646 and not set(groups[i] for i in fit)&
        set(groups[i] for i in h['calibration']+h['held']),'Leakage')
    if smoke:
        order=order[:30]
    spec=dict(ref,script=file_sha256(Path(__file__)),static_script=ref['script'],static_identity=key0,
        objective='equal-task within-label pair logistic plus 0.5 squared logit drift',
        smoke=smoke,fit=len(order),steps=math.ceil(len(order)/30),order=object_sha256(order),control=not smoke)
    key=object_sha256(spec)
    if resume:
        need(json.loads((root/'manifest.json').read_bytes())['identity']==key and not (root/'COMPLETE.json').exists(), 'Resume')
    else:
        atomic(root/'manifest.json',dict(identity=key,**spec))
    log(root,'protocol',**spec)
    seed_all(seed)
    model=make_base(cfg,opt).eval().requires_grad_(False)
    restore_task(model,h['task'])
    original=digest_state(model.state_dict())
    need(original==done['original'],'Changed backbone')
    bank=nn.ModuleList()
    for i in spec['blocks']:
        layer=model.foundation.dino.backbone.blocks[i-1].attn.qkv
        member=core.ProtectedQV(layer,spec['rank'],spec['protected']).cuda()
        layer.register_forward_hook(member.add)
        bank.append(member)
    optimizer=torch.optim.AdamW(bank.parameters(),lr=spec['lr'],weight_decay=spec['wd'])
    latest=root/'last.pth'
    begin=off=0
    coverage=torch.zeros(25,dtype=torch.long,device='cuda')
    if resume:
        st=load(latest)
        need(st['key']==key and st['original']==original,'Checkpoint mismatch')
        bank.load_state_dict(st['adapter'])
        optimizer.load_state_dict(st['optimizer'])
        coverage.copy_(st['pairs'])
        begin,off=st['step'],st['off']
        need(off==min(len(order),30*begin),'Offset')
    names=[ds.samples[i].file_name for i in order]
    images=OrderedImages(ds,cfg,spec['batch'],4,seed)
    batches=iter(images.order(order[off:]))
    for step in range(begin,spec['steps']):
        window=min(30,len(order)-off)
        ratio=(step+1)/spec['steps']
        t=max(0.,ratio-spec['warmup'])/(1.-spec['warmup'])
        lr=spec['lr']*min(1.,ratio/spec['warmup'])*(.55+.45*math.cos(math.pi*t))
        optimizer.param_groups[0]['lr']=lr
        optimizer.zero_grad(set_to_none=True)
        cost=torch.zeros(2,device='cuda')
        for k in range(math.ceil(window/spec['batch'])):
            batch=next(batches)
            n=check_batch_names([batch],names,off)
            x=batch['image'].cuda(non_blocking=True)
            y=truth(batch).cuda(non_blocking=True)
            for m in bank:
                m.enabled=False
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                z0=core.forward(model,x)
            for m in bank:
                m.enabled=True
            with torch.autocast('cuda',dtype=torch.bfloat16):
                z=core.forward(model,x)
            if not step and not k:
                need(torch.equal(z,z0),'Zero bank not equivalent')
                log(root,'zero_equivalence',n=n,parameters=sum(p.numel() for p in bank.parameters()))
            a,r,n_pair=pair_cost(z,z0,y)
            coverage+=n_pair
            if k==0 and (step%15==0 or step==spec['steps']-1):
                log(root,'task_grad',step=step+1,**core.grad_record(a,r,bank))
            ((a+r)*(.5*n/window)).backward()
            cost+=torch.stack((a,r)).detach()*(n/window)
            off+=n
            del a,r,z,z0
        norm=torch.nn.utils.clip_grad_norm_(bank.parameters(),spec['clip'],error_if_nonfinite=True)
        optimizer.step()
        need(all(p.grad is None for p in model.parameters()),'Nonadapter gradient')
        if (step+1)%20==0 or not step or off==len(order):
            log(root,'update',step=step+1,n=off,loss=cost.tolist(),grad=float(norm),lr=lr,
                peak_mib=torch.cuda.max_memory_reserved()//2**20)
        if (step+1)%40==0 or not step or off==len(order):
            atomic(latest,dict(key=key,original=original,step=step+1,off=off,adapter=bank.state_dict(),
                              pairs=coverage,optimizer=optimizer.state_dict()))
    need(next(batches,None) is None and off==len(order) and digest_state(model.state_dict())==original,'Coverage')
    with torch.no_grad():
        leakage=[float((m.u.double().transpose(1,2)@m.basis().double()).norm()/m.basis().norm().clamp_min(1.e-12)) for m in bank]
        need(all(float(m.basis().norm())>0. for m in bank) and max(leakage)<1.e-4,'Projection')
        log(root,'coverage',n=off,projection=leakage,original=original,order=spec['order'],pairs=coverage.tolist())
    files={}
    if not smoke:
        del batches,images
        ev=OrderedImages(ds,cfg,15,4,seed)
        files['pilot']=core.eval_rgb(root,model,bank,ev,ds,shuffled(h['held'],23275),device_copy(dep),archive)
        files['seen']=core.eval_seen(root,model,bank,ev,ds,shuffled(fit,seed+101)[:1312],device_copy(dep))
        need(digest_state(model.state_dict())==original,'Base changed')
    atomic(root/'COMPLETE.json',dict(identity=key,files=files,fit=off,test=False,smoke=smoke,
            original=original,checkpoint=file_sha256(latest)))
    log(root,'complete',n=off,smoke=smoke,identity=key)


if __name__=='__main__':
    import msvcrt
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    args.root.mkdir(exist_ok=args.resume)
    with (args.root/'lock').open('a+b') as fp:
        fp.seek(0)
        msvcrt.locking(fp.fileno(),msvcrt.LK_NBLCK,1)
        run(**vars(args))
