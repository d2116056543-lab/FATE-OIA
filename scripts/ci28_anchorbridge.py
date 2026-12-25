"""Frozen RGB experiment: independent visual learning and semantic credit controls."""
import argparse
import copy
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


ARMS=('base','vision','shift','anchor','hard','soft','regret','shuffle')
ONE=('shift','hard','soft','regret','shuffle')
SEED=282113
STEPS=389
GATE=dict(ap=.0035,macro=.003,missing=.008,same=.010,marked=-.005,front=-.002,
          shift=.002,visual=.005,shuffle=.002)
DESIGN=dict(arms=list(ARMS),gate=GATE,epochs=4,lr=.00075,wd=.03,threshold=.5,rank=.2,
            visual_fraction=1./3.,regret_scale=1./3.,regret_temperature=.25,warmup=1,depth=[3,7,12],mirror=False,
            scope='Train-side only. No change to attention or reason training. No feature caching.')


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def read(p):
    return json.loads(p.read_bytes())


def build(parent):
    nets=nn.ModuleDict({k:copy.deepcopy(parent) for k in ARMS})
    for k in ONE:
        h=nets[k]
        h.threshold=nn.Parameter(h.prior.new_full((21,),DESIGN['threshold']))
        h.extra=nn.Parameter(h.prior.new_zeros(4))
    nets['vision'].factor.requires_grad_(False)
    return nets,torch.optim.AdamW(nets.parameters(),lr=DESIGN['lr'],weight_decay=DESIGN['wd'])


def field(d,h,raw,k):
    fine=raw.flatten(1,2)
    a,_,nodes=h.a(fine,h.geo)
    r=h.r(fine,h.geo)[0]+h.bias
    vis=a[:,:4]+a[:,4:]@h.residual.T
    rest=h.interact(nodes[:,:4].mean(1))@h.cross.T
    prior=h.prior[4:].logit()
    e0=vis@h.states.T+rest+h.combos
    if k=='vision':
        e=e0
        s=torch.zeros_like(vis)
    else:
        if k in ONE:
            # tanh(softplus(x)/2) == sigmoid(x-log(2)).
            phi=(r.detach()-prior-F.softplus(h.threshold)-math.log(2.)).sigmoid()
            s=phi@(h.signs*F.softplus(h.factor)).T+h.extra
        else:
            s=d.center(r,prior)@(h.signs*F.softplus(h.factor)).T
        if k=='hard':
            e=(vis.detach()+s)@h.states.T+rest.detach()+h.combos.detach()
        else:
            e=(vis+s)@h.states.T+rest+h.combos
    return dict(z=torch.cat((d.marginal(e,h.states),r),1),energy=e),e0,s


def risk(d,ex,h,k,raw,y,t,teacher=None):
    if k=='base':
        pred=h(raw)
        return d.losses(pred,y,h.prior)[0].mean()+.2*ex.ranking(pred['z'],y),None
    pred,e0,_=field(d,h,raw,k)
    total=d.losses(pred,y,h.prior)[0].mean()+.2*ex.ranking(pred['z'],y)
    if k in ('vision','shift'):
        return total,None
    z0=d.marginal(e0,h.states)
    target=(y[:,:4].long()*(1<<torch.arange(4,device=y.device))).sum(1)
    def ce(e):
        return -e.log_softmax(-1).gather(-1,target[:,None]).squeeze(-1)
    def rank(z):
        gap=z[:,None]-z[None,:]
        pos=y[:,:4].bool()
        w=(pos[:,None]&~pos[None,:]).float()
        return ((w*F.softplus(-gap)).sum((0,1))/w.sum((0,1)).clamp_min(1.e-6)).mean()
    base,full=ce(e0),ce(pred['energy'])
    if k=='hard':
        # Use the very same reduction shapes as the pure-vision arm, including the
        # detached reason columns, to make visual-parameter identity testable.
        visual=dict(z=torch.cat((z0,pred['z'][:,4:].detach()),1),energy=e0)
        loss=d.losses(visual,y,h.prior)[0].mean()+.2*ex.ranking(visual['z'],y)
        extra=loss-base.mean()-.1*rank(z0)
        return total+loss-extra.detach(),None
    v,live=rank(z0),rank(pred['z'][:,:4])
    loss=total+(base.mean()-full.mean()+.1*(v-live))/3.
    if k=='soft':
        return loss,(full-base).detach()
    if k not in ('regret','shuffle'):
        return loss,None
    # Intervene on the whole 16-state energy. Both arms use the same distribution
    # of per-image mixture coefficients within a batch, not a different loss scale.
    gap=teacher
    require(gap is not None and not gap.requires_grad,'Regret must come from the detached soft arm')
    w=(gap/DESIGN['regret_temperature']).sigmoid()
    tilt=(w-w.mean())*(max(0.,min(1.,(t-STEPS)/STEPS))*DESIGN['regret_scale'])
    if k=='shuffle':
        tilt=tilt.roll(1)
    return loss+(tilt*(full-base)).mean(),torch.stack([gap.mean(),gap.abs().mean(),tilt.std(unbiased=False),
        (tilt*gap).mean(),(gap>0).float().mean(),(2./3.+tilt).mean(),tilt.min(),tilt.max()])


def split(h):
    reasons=[*h.r.parameters(),h.bias]
    bridge=[h.factor]+([h.threshold,h.extra] if hasattr(h,'threshold') else [])
    exclude=set(map(id,reasons+bridge))
    vis=[p for p in h.parameters() if id(p) not in exclude]
    return vis,reasons,bridge


def step(d,ex,nets,opt,raw,y,t):
    frac=t/(STEPS*4)
    lr=.00075*min(1.,frac/.08)*(.55+.45*math.cos(math.pi*max(0.,frac-.08)/.92))
    opt.param_groups[0]['lr']=lr
    opt.zero_grad(set_to_none=True)
    stats,teacher={},None
    for k,h in nets.items():
        loss,extra=risk(d,ex,h,k,raw,y,t,teacher)
        if k=='soft':
            teacher,extra=extra,None
        loss.backward()
        vis,reasons,bridge=split(h)
        def clip(params):
            return nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        if k in ('vision','hard'):
            v=clip(vis)
            b=clip(bridge) if k=='hard' else loss.new_zeros(())
        else:
            skip=set(map(id,reasons))
            b=torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in bridge]))
            v=clip([p for p in h.parameters() if id(p) not in skip])
        row=torch.stack([loss.detach(),v,clip(reasons),b])
        stats[k]=torch.cat((row,extra)) if extra is not None else row
    opt.step()
    return lr,stats


@torch.no_grad()
def predict(d,nets,raw):
    out={}
    for k,h in nets.items():
        pred,e0,s=field(d,h,raw,k)
        out[k]=pred['z']
        out[k+'_off']=d.marginal(e0,h.states)
        out[k+'_s']=s
        if k=='base':
            require(torch.equal(h(raw)['z'],pred['z']),'Wrong reference function')
    require(torch.equal(out['hard_off'],out['vision_off']) and torch.equal(out['vision_off'],out['vision'][:,:4])
            and all(torch.equal(out[k][:,4:],out['base'][:,4:]) for k in ARMS),'Unpaired vision or reasons')
    return out


def check_shared(nets,digest):
    fingerprints={}
    for k,h in nets.items():
        fingerprints[k]=[digest([p for p in part]) for part in split(h)]
    require(len({h[1] for h in fingerprints.values()})==1 and fingerprints['vision'][0]==fingerprints['hard'][0],
            'Reason or independent vision discrepancy')
    return fingerprints


@torch.no_grad()
def evaluate(root,tag,d,nets,backbone,ref,loader,ds,idx,groups,parent):
    from fate_oia.engine.ci26_base import truth,log
    from fate_oia.engine.ci27_replay import atomic_npz
    from fate_oia.engine.train_ci26 import check_batch_names
    nets.eval()
    names=[ds.samples[i].file_name for i in idx]
    data,pos={},0
    for batch in loader.order(idx):
        n=check_batch_names([batch],names,pos)
        raw=backbone(batch['image'].cuda(non_blocking=True),ref)['reg12']
        out=predict(d,nets,raw)
        out['y']=truth(batch).bool()
        for k,v in out.items():
            data.setdefault(k,[]).append(v.cpu().numpy())
        pos+=n
        if pos%900==0 or pos==len(names):
            log(root,'eval',n=pos,tag=tag)
    arr={k:np.concatenate(v) for k,v in data.items()}
    arr.update(idx=np.array(idx),group=groups[idx],names=np.array(names))
    with np.load(parent/(tag+'.npz'),allow_pickle=False) as prior:
        require(pos==len(names) and all(np.array_equal(arr[k],prior[k]) for k in ('idx','group','names','y'))
                and np.array_equal(arr['base'],prior['reg12']),'Paired evaluation mismatch')
    require(all(np.isfinite(v).all() for k,v in arr.items() if k!='names'),'Nonfinite predictions')
    log(root,'paired',tag=tag,n=pos,exact=True)
    return atomic_npz(root/(tag+'.npz'),**arr)


def run(root,paths,scout,permit,resume):
    from fate_oia.engine.ci26_base import OrderedImages,atomic,digest_state,file_sha256,load,log,object_sha256,truth
    from fate_oia.engine.train_ci26 import shuffled,check_batch_names,verify_space
    spec=importlib.util.spec_from_file_location('scout',scout)
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    gate=read(permit)
    path=Path('../ci28_adga01')
    pre=read(path/'COMPLETE.json')
    require(pre['identity']==gate['identity'] and pre['files']==gate['files'] and not pre['test'] and
            all(file_sha256(path/(k+'.npz'))==v for k,v in pre['files'].items()) and
            'cal_zero_logit' in gate and 'outer_zero_logit' in gate and
            file_sha256(scout)==read(Path('../ci28_scout01/manifest.json'))['script'],'Precheck unavailable')
    parent,tm,te,deps,mods,cfg,opt,ds,backbone,prior,groups,fit,cal,outer=obj.context(paths)
    d,ex,ref,trunk=mods
    nets,optim=build(prior['reg12'])
    del prior
    init=digest_state(nets['base'].state_dict())
    require(init==tm['initial'][1] and [len(fit),len(cal),len(outer)]==[11646,1312,3124],'Schedule changed')
    m=dict(source=tm['source'],scan=tm['scan'],script=file_sha256(Path(__file__)),scout=file_sha256(scout),
           parent=tm['identity'],modules=deps,design=DESIGN,seed=SEED,steps=STEPS,epochs=4,
           params={k:sum(p.numel() for p in h.parameters() if p.requires_grad) for k,h in nets.items()},
           test=False,feature_cache=False,initial=init,backbone=tm['backbone'],weight_sha=tm['weight_sha'],
           batch=30,fit=11646,cal=1312,outer=3124,split=tm['split'],permit=file_sha256(permit),precheck=gate['identity'])
    m['identity']=object_sha256(m)
    verify_space(root,opt)
    start=0
    last=root/'last.pth'
    if resume:
        require(read(root/'manifest.json')==m and not (root/'COMPLETE.json').exists(),'Invalid resume')
        if last.exists():
            ck=load(last)
            require(ck['identity']==m['identity'] and 0<ck['step']<=4*STEPS,'Invalid step')
            start=ck['step']
            nets.load_state_dict(ck['nets'])
            optim.load_state_dict(ck['optimizer'])
            log(root,'resume',step=start)
    else:
        atomic(root/'manifest.json',m)
        log(root,'init',identity=m['identity'],params=m['params'])
    reps=[json.loads(row) for row in (parent/'events.jsonl').read_bytes().splitlines() if b'"event":"coverage"' in row]
    require(len(reps)==4,'Incomplete reference')
    loader=OrderedImages(ds,cfg,30,4,SEED)
    for ep in range(start//STEPS,4):
        order=shuffled(fit,SEED+ep+1)
        names=[ds.samples[i].file_name for i in order]
        pos=max(0,(start-ep*STEPS)*30)
        nets.train()
        for j,batch in enumerate(loader.order(order[pos:]),pos//30):
            t=ep*STEPS+j+1
            n=check_batch_names([batch],names,pos)
            raw=backbone(batch['image'].cuda(non_blocking=True),ref)['reg12']
            if t==1:
                out=predict(d,nets,raw)
                require(all(torch.equal(out[k],out['shift']) for k in ONE),'Wrong starting point')
                log(root,'preflight',exact=True,n=n)
            lr,diag=step(d,ex,nets,optim,raw,truth(batch).cuda(),t)
            pos+=n
            if j%60==0 or pos==len(order):
                require(all(torch.isfinite(v).all() and (v[:3]>0).all() and (v[3]>0)==(k!='vision')
                            for k,v in diag.items()),'Gradient path')
                log(root,'update',epoch=ep+1,n=pos,step=t,lr=lr,diag={k:v.tolist() for k,v in diag.items()},
                    peak_mib=torch.cuda.max_memory_reserved()//2**20)
            del raw
            if pos==len(fit):
                hashes={k:digest_state(v.state_dict()) for k,v in nets.items()}
                require(object_sha256(order)==reps[ep]['order'] and hashes['base']==reps[ep]['weights']['reg12'],
                        'Baseline training drift')
                require((len({hashes[k] for k in ('soft','regret','shuffle')})==1)==(ep==0),'Warmup drift')
                log(root,'coverage',n=pos,step=t,epoch=ep+1,order=reps[ep]['order'],weights=hashes,
                    parts=check_shared(nets,digest_state))
            if t==1 or j%100==99 or pos==len(fit):
                verify_space(root,opt)
                atomic(last,dict(identity=m['identity'],nets=nets.state_dict(),optimizer=optim.state_dict(),step=t))
        require(pos==len(fit),'Incomplete epoch')
    weights=digest_state(nets.state_dict())
    ck=load(last)
    require(ck['identity']==m['identity'] and ck['step']==4*STEPS and digest_state(ck['nets'])==weights,'Journal drift')
    nets.load_state_dict(ck['nets'])
    seen=shuffled(fit,SEED+101)[:len(cal)]
    files={tag:evaluate(root,tag,d,nets,backbone,ref,loader,ds,idx,groups,parent) for tag,idx in
           [('cal',cal),('seen',seen),('outer',outer)]}
    require(digest_state(nets.state_dict())==weights and digest_state(backbone.state_dict())==te['backbone'],
            'Weight drift')
    atomic(root/'COMPLETE.json',dict(identity=m['identity'],test=False,steps=4*STEPS,n=len(outer),weights=weights,
           files=files,checkpoint=file_sha256(last)))
    log(root,'complete',n=3124,steps=4*STEPS,weights=weights)


if __name__=='__main__':
    import msvcrt
    parser=argparse.ArgumentParser()
    for name in ('root','scout','permit','source','exchange','addon','trunk'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--resume',action='store_true')
    args=vars(parser.parse_args())
    path,resume=args.pop('root'),args.pop('resume')
    scout,permit=args.pop('scout'),args.pop('permit')
    path.mkdir(exist_ok=resume)
    with (path/'lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            run(path,args,scout,permit,resume)
        except Exception as exc:
            from fate_oia.engine.ci26_base import log
            log(path,'failed',error=type(exc).__name__,message=str(exc)[:550])
            raise
