"""Source-held-out intervention: only the visual Q/V maps can move. Real RGB, no map targets."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from fate_oia.engine.ci26_base import (OrderedImages, atomic, digest_state, file_sha256, load,
    log, make_base, object_sha256, restore_task, seed_all, truth, task_state)
from fate_oia.engine.ci26_deploy import deploy, device_copy
from fate_oia.engine.ci27_data import data, load_plan
from fate_oia.engine.ci27_replay import atomic_npz
from fate_oia.engine.train_ci26 import source_id, shuffled, check_batch_names
from fate_oia.engine.train_ci27_screen import checked_heads


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


class ProtectedQV(nn.Module):
    """Project updates away from the leading left singular subspace, not data-dependent maps."""
    def __init__(self, fused, rank=8, keep=32):
        super().__init__()
        d = fused.in_features
        need(fused.out_features==3*d and d==384, 'Expected fused small DINO')
        self.d = d
        w = fused.weight.detach().float().cpu().view(3,d,d)[[0,2]]
        self.register_buffer('u',torch.linalg.svd(w,full_matrices=False).U[:,:,:keep].contiguous())
        self.down = nn.Parameter(torch.randn(2,rank,d)/math.sqrt(d))
        self.up = nn.Parameter(torch.zeros(2,d,rank))
        self.enabled = True

    def basis(self):
        with torch.autocast('cuda',enabled=False):
            # The rest of Replay uses TF32. Do not change its global precision to fix this small projection.
            u=self.u.double()
            return (self.up.double()-u@(u.transpose(1,2)@self.up.double())).float()

    def add(self, module, inputs, out):
        if not self.enabled:
            return out
        x = inputs[0]
        q,v = F.linear(x,self.down.flatten(0,1)).chunk(2,-1)
        b = self.basis()
        dq,dv = F.linear(q,b[0]), F.linear(v,b[1])
        return out + torch.cat((dq,torch.zeros_like(dq),dv),-1).to(out.dtype)


def forward(net,x):
    # The historical extractor has unconditional no_grad and detach. Run the same blocks
    # explicitly: only the low-rank hooks require gradients, and SDPA stays in eval mode.
    d = net.foundation.dino
    need(tuple(d.selected_layers)==(3,7,11) and not d.backbone.training, 'Unexpected blocks')
    h = d.backbone.prepare_tokens(x)
    states=[]
    for i,block in enumerate(d.backbone.blocks,1):
        if i>11:
            break
        need(block.attn.ci26_fast and not block.attn.training,'Inactive SDPA')
        h = block(h)
        if i in d.selected_layers:
            states.append(d.backbone.norm(h))
    patch = torch.stack([s[:,1:] for s in states],1)
    cls = torch.stack([s[:,0] for s in states],1)
    field = dict(patch_tokens_by_layer=patch,cls_tokens_by_layer=cls,patch_tokens_last=patch[:,-1],
                 cls_token_last=cls[:,-1],grid_hw=d.grid_hw,original_tokens=d.original_tokens)
    out = net.decode_from_field(field,action_scale=1.,reason_scale=.6)
    return torch.cat((out['action_logits_final'],out['reason_logits_final']),1).float()


def grad_record(a,r,bank):
    # Diagnostics only. No gradient surgery or task-weight tuning in this control.
    pars = list(bank.parameters())
    ga,gr = [torch.autograd.grad(l,pars,retain_graph=True) for l in (a,r)]
    def panel(grad):
        return torch.stack([torch.cat((u.flatten(),v.flatten())) for u,v in zip(grad[::2],grad[1::2])])
    x,y = panel(ga),panel(gr)
    need((x.norm(dim=1)>0).all() and (y.norm(dim=1)>0).all(),'Disconnected block')
    return dict(act=x.norm(dim=1).tolist(),exp=y.norm(dim=1).tolist(),cos=F.cosine_similarity(x,y,dim=1).tolist(),
                global_cos=float(F.cosine_similarity(x.flatten(),y.flatten(),dim=0)))


@torch.no_grad()
def eval_rgb(root,net,bank,images,ds,order,dep,archive):
    with np.load(archive,allow_pickle=False) as ref:
        names=ref['names'].tolist()
        need(ref['idx'].tolist()==order and np.array_equal(ref['tau'],dep['tau'].cpu().numpy()),'Reference drift')
        p0,y0,orig,flip = (ref[k] for k in ('p','y','action_logits_final','mirror_action_logits_final'))
        reason = ref['reason_logits_final']
    need(names==[ds.samples[i].file_name for i in order],'Coverage')
    pos,rows=0,[]
    for j,batch in enumerate(images.order(order)):
        n=check_batch_names([batch],names,pos)
        s=slice(pos,pos+n)
        x=batch['image'].cuda(non_blocking=True)
        need(np.array_equal(truth(batch).bool().numpy(),y0[s]),'Outer label drift')
        pairs=[]
        for enabled in (False,True):
            for member in bank:
                member.enabled=enabled
            with torch.autocast('cuda',dtype=torch.bfloat16):
                f=forward(net,x.flip(-1))[:,:4]
                z=forward(net,x)
            p=deploy(z,f[:,[0,1,3,2]],dep)
            need(torch.isfinite(p).all(),'Invalid score')
            if not enabled:
                need(np.array_equal(z.cpu().numpy(),np.c_[orig[s],reason[s]]) and
                     np.array_equal(f.cpu().numpy(),flip[s]) and np.array_equal(p.cpu().numpy(),p0[s]),
                     'Off-control did not reproduce archived data at '+str(pos))
            pairs.append(p.cpu().numpy())
        rows.append(pairs[1])
        pos+=n
        if j%40==0 or pos==len(order):
            log(root,'eval_rgb',n=pos,control_exact=pos)
    need(pos==3124,'Incomplete evaluation')
    return atomic_npz(root/'pilot.npz',names=np.array(names),idx=np.array(order),p0=p0,p=np.concatenate(rows),
                      y=y0,tau=dep['tau'].cpu().numpy())


@torch.no_grad()
def eval_seen(root,net,bank,images,ds,order,dep):
    names=[ds.samples[i].file_name for i in order]
    pos,rows,labels=0,[],[]
    for batch in images.order(order):
        pos+=check_batch_names([batch],names,pos)
        x=batch['image'].cuda(non_blocking=True)
        predictions=[]
        for active in (False,True):
            for m in bank:
                m.enabled=active
            with torch.autocast('cuda',dtype=torch.bfloat16):
                f=forward(net,x.flip(-1))[:,:4]
                z=forward(net,x)
            predictions.append(deploy(z,f[:,[0,1,3,2]],dep).cpu().numpy())
        rows.append(np.stack(predictions,axis=1))
        labels.append(truth(batch).bool().numpy())
        if pos%600==0:
            log(root,'eval_seen',n=pos)
    results=np.concatenate(rows)
    need(pos==1312 and np.isfinite(results).all(),'Incomplete seen control')
    return atomic_npz(root/'seen.npz',names=np.array(names),idx=np.array(order),p0=results[:,0],p=results[:,1],
                      y=np.concatenate(labels),tau=dep['tau'].cpu().numpy())


def run(root,resume,smoke):
    cfg,opt,ds,_=data()
    scan=Path('../ci27_scan01/data.json')
    score_dir=Path('../ci28_scores01')
    archive=score_dir/'outer.npz'
    spec0=json.loads((score_dir/'manifest.json').read_bytes())
    need(spec0['source']==source_id() and spec0['scan']==file_sha256(scan) and
         file_sha256(archive)==json.loads((score_dir/'COMPLETE.json').read_bytes())['files']['outer'],'Input provenance')
    g,split=load_plan(scan,ds)
    heads,prev=checked_heads(Path('../ci27_screen01'),scan,g,split,False)
    h=heads[4]
    task=digest_state(h['task'])
    dep=load(Path('../ci27_reader01/calibration_4.pth'))['dep']
    need(prev['identity']==spec0['primary'] and dep['hash']==digest_state({k:v for k,v in dep.items() if k!='hash'}),
         'Predictor drift')
    fit=sorted(set(h['fit'])-set(h['calibration']))
    need(len(fit)==11646 and not set(g[i] for i in fit)&set(g[i] for i in h['calibration']+h['held']),'Leakage')
    seed=282017
    order=shuffled(fit,seed)
    if smoke:
        order=order[:30]
    spec=dict(script=file_sha256(Path(__file__)),source=source_id(),primary=prev['identity'],task=task,
              decoder=dep['hash'],scores=spec0['identity'],order=object_sha256(order),scan=file_sha256(scan),
              seed=seed,fit=len(order),batch=10,epochs=1,control=not smoke,smoke=smoke,train_visual_cache=False,
              test=False,blocks=list(range(4,12)),rank=8,protected=32,objective='equal-task OIA BCE',
              optimizer='AdamW',lr=.00015,wd=.01,warmup=.08,clip=1.,steps=math.ceil(len(order)/30))
    key=object_sha256(spec)
    if resume:
        need(json.loads((root/'manifest.json').read_bytes())['identity']==key and not (root/'COMPLETE.json').exists(),
             'Changed protocol or completed')
    else:
        atomic(root/'manifest.json',dict(identity=key,**spec))
    log(root,'protocol',**spec)
    seed_all(seed)
    model=make_base(cfg,opt).eval().requires_grad_(False)
    restore_task(model,h['task'])
    original=digest_state(model.state_dict())
    need(digest_state(task_state(model))==task,'Wrong head')
    bank=nn.ModuleList()
    for i in spec['blocks']:
        layer=model.foundation.dino.backbone.blocks[i-1].attn.qkv
        member=ProtectedQV(layer,spec['rank'],spec['protected']).cuda()
        layer.register_forward_hook(member.add)
        bank.append(member)
    optimizer=torch.optim.AdamW(bank.parameters(),lr=spec['lr'],weight_decay=spec['wd'])
    begin,off=0,0
    latest=root/'last.pth'
    if resume:
        st=load(latest)
        need(st['key']==key and st['original']==original,'Recovery drift')
        bank.load_state_dict(st['adapter'])
        optimizer.load_state_dict(st['optimizer'])
        begin,off=st['step'],st['off']
        need(off==min(len(order),30*begin),'Offset mismatch')
    names=[ds.samples[i].file_name for i in order]
    images=OrderedImages(ds,cfg,spec['batch'],4,seed)
    batches=iter(images.order(order[off:]))
    for step in range(begin,spec['steps']):
        window=min(30,len(order)-off)
        ratio=(step+1)/spec['steps']
        t=max(0.,ratio-spec['warmup'])/(1.-spec['warmup'])
        lr=spec['lr']*(min(1.,ratio/spec['warmup'])*(.55+.45*math.cos(math.pi*t)) if not smoke else 1.)
        optimizer.param_groups[0]['lr']=lr
        optimizer.zero_grad(set_to_none=True)
        cost=torch.zeros(2,device='cuda')
        for k in range(math.ceil(window/spec['batch'])):
            batch=next(batches)
            n=check_batch_names([batch],names,off)
            x=batch['image'].cuda(non_blocking=True)
            y=truth(batch).cuda(non_blocking=True)
            if not step and not k:
                with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                    control=model(x,action_scale=1.,reason_scale=.6)
                    z0=torch.cat((control['action_logits_final'],control['reason_logits_final']),1).float()
                    del control
            with torch.autocast('cuda',dtype=torch.bfloat16):
                z=forward(model,x)
            if not step and not k:
                need(torch.equal(z,z0),'Nonzero initialization')
                log(root,'zero_equivalence',n=n,parameters=sum(p.numel() for p in bank.parameters()))
            val=F.binary_cross_entropy_with_logits(z,y,reduction='none')
            a,r=val[:,:4].mean(),val[:,4:].mean()
            if k==0 and (step%15==0 or step==spec['steps']-1):
                log(root,'task_grad',step=step+1,**grad_record(a,r,bank))
            ((a+r)*(.5*n/window)).backward()
            cost+=torch.stack((a,r)).detach()*(n/window)
            off+=n
            del a,r,val,z
        norm=torch.nn.utils.clip_grad_norm_(bank.parameters(),spec['clip'],error_if_nonfinite=True)
        optimizer.step()
        need(all(p.grad is None for p in model.parameters()),'Nonadapter gradient')
        if (step+1)%20==0 or not step or off==len(order):
            log(root,'update',step=step+1,n=off,loss=cost.tolist(),grad=float(norm),lr=lr,
                peak_mib=torch.cuda.max_memory_reserved()//2**20)
        if (step+1)%40==0 or not step or off==len(order):
            atomic(latest,dict(key=key,original=original,step=step+1,off=off,adapter=bank.state_dict(),
                               optimizer=optimizer.state_dict()))
    need(next(batches,None) is None and off==len(order) and digest_state(model.state_dict())==original,'Coverage/weight')
    with torch.no_grad():
        leakage=[float((m.u.double().transpose(1,2)@m.basis().double()).norm()/m.basis().norm().clamp_min(1.e-12)) for m in bank]
        need(all(float(m.basis().norm())>0. for m in bank) and max(leakage)<1.e-4,'Bad projection')
        log(root,'coverage',n=off,projection=leakage,original=original,order=spec['order'])
    files={}
    if not smoke:
        del batches,images
        ev=OrderedImages(ds,cfg,15,4,seed)
        files['pilot']=eval_rgb(root,model,bank,ev,ds,shuffled(h['held'],23275),device_copy(dep),archive)
        files['seen']=eval_seen(root,model,bank,ev,ds,shuffled(fit,seed+101)[:1312],device_copy(dep))
        need(digest_state(model.state_dict())==original,'Evaluation mutated the base')
    atomic(root/'COMPLETE.json',dict(identity=key,files=files,fit=off,test=False,smoke=smoke,
        original=original,checkpoint=file_sha256(latest)))
    log(root,'complete',n=off,smoke=smoke,identity=key)


if __name__=='__main__':
    import msvcrt
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    args.root.mkdir(exist_ok=args.resume)
    with (args.root/'lock').open('a+b') as fp:
        fp.seek(0)
        msvcrt.locking(fp.fileno(),msvcrt.LK_NBLCK,1)
        run(**vars(args))
