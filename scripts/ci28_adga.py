"""Compare a rejectable spatial measure with temperature and geometric controls, RGB only."""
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


ARMS=('base','temperature','geometry','visual')
SEED,STEPS=282113,389
PARAMS=dict(base=608297,temperature=608305,geometry=608327,visual=608522)
DESIGN=dict(arms=list(ARMS),epochs=4,beta=-1.5,tau=2.5,cut=0.,locations=3600,cal=1312,
            lr=.00075,wd=.03,rank=.20,depth=[3,7,12],mirror=False,local=False,
            constant='mean of the visual null term across all positions and calibration images',
            gate=dict(ap=.004,threshold=.003,competitor=.002,front=-.002,reason=.002,
                      minimum=.05,maximum=.85,drop=.001,turn=-.003,transfer=.40))


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    return json.loads(path.read_bytes())


def load_module(path):
    spec=importlib.util.spec_from_file_location('scout',path)
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def density(d,beta,linear=False):
    ell=d if linear else d-F.softplus(-d)
    sink=beta+math.log(d.shape[-1]/2.)
    share=(ell.logsumexp(-1)-sink).sigmoid()
    return ell.softmax(-1),share


class Temperature(nn.Module):
    def __init__(self,track):
        super().__init__()
        self.track=track
        self.register_buffer('origin',track.temp.detach().clone())

    @property
    def temp(self):
        return self.track.temp

    def forward(self,raw,geo):
        a=self.track
        w=(a.query@a.key).transpose(0,1)*a.layers.softmax(-1)[:,:,None]
        s=F.linear(raw,w.flatten(1)/8.)+F.linear(geo,a.loc)
        # Match the original scalar division bit-for-bit at step zero on CUDA.
        now=F.softplus(a.temp)
        scale=1.+(F.softplus(self.origin)-now)/(now+.35)
        weights=((s/DESIGN['tau'])*scale).transpose(1,2).softmax(-1)
        nodes=a.value(weights@raw)
        return (nodes*a.readout).sum(-1),weights.reshape(len(raw),8,144,25).sum(-1),nodes


class Rejectable(nn.Module):
    def __init__(self,track,visual):
        super().__init__()
        self.track=track
        self.null_loc=nn.Parameter(track.loc.new_zeros((1,6)))
        self.threshold=nn.Parameter(track.loc.new_zeros(8))
        self.beta=nn.Parameter(track.loc.new_full((8,),DESIGN['beta']))
        self.null_query=nn.Parameter(track.query.new_zeros((3,1,64))) if visual else None
        self.null_layers=nn.Parameter(track.layers.new_zeros((1,3))) if visual else None
        self.mode='live'
        self.constant=None

    def forward(self,raw,geo):
        a=self.track
        w=(a.query@a.key).transpose(0,1)*a.layers.softmax(-1)[:,:,None]
        s=F.linear(raw,w.flatten(1)/8.)+F.linear(geo,a.loc)
        background=F.linear(geo,self.null_loc)
        visual=None
        if self.null_query is not None:
            u=(self.null_query@a.key).transpose(0,1)*self.null_layers.softmax(-1)[:,:,None]
            visual=F.linear(raw,u.flatten(1)/8.)
            background=background+(self.constant if self.mode=='constant' else visual)
        tau=F.softplus(a.temp)+.35
        d=((s-background-self.threshold)/tau).transpose(1,2)
        weights,share=density(d,self.beta,self.mode=='linear')
        nodes=a.value(weights@raw)
        # Applying the mass before LayerNorm would make the option to abstain nearly ineffective.
        if self.mode!='unit':
            nodes=nodes*share.unsqueeze(-1)
        if not self.training and self.mode=='live':
            self.observed={'reject':1.-share,'neff':(-(weights*weights.clamp_min(1.e-30).log()).sum(-1)).exp()}
            if visual is not None:
                self.observed.update(vmean=visual.mean((1,2)),vstd=visual.std((1,2),unbiased=False))
        mass=weights.reshape(len(raw),8,144,25).sum(-1)*share.unsqueeze(-1)
        return (nodes*a.readout).sum(-1),mass,nodes


def build(parent):
    models=nn.ModuleDict({k:copy.deepcopy(parent) for k in ARMS})
    init=math.log(math.expm1(DESIGN['tau']-.35))
    for key in ARMS[1:]:
        a=models[key].a
        a.temp=nn.Parameter(a.loc.new_full((8,),init))
        models[key].a=Temperature(a) if key=='temperature' else Rejectable(a,key=='visual')
    require({k:sum(p.numel() for p in v.parameters()) for k,v in models.items()}==PARAMS,'Parameter count')
    require(len({p.data_ptr() for p in models.parameters()})==sum(len(list(m.parameters())) for m in models.values()),
            'Shared parameters between arms')
    return models,torch.optim.AdamW(models.parameters(),lr=DESIGN['lr'],weight_decay=DESIGN['wd'])


@torch.no_grad()
def common(models,raw):
    out={k:net(raw)['z'] for k,net in models.items()}
    old=copy.deepcopy(models['temperature'])
    old.a=old.a.track
    z=old(raw)['z']
    delta=(z-out['base']).abs()
    record=dict(old_temp=float((F.softplus(old.a.temp)+.35)[0]),old_max=float(delta.max()),
                old_changed=int((delta>0).sum()),new_max=float((out['temperature']-out['base']).abs().max()),
                geometry_max=float((out['geometry']-out['visual']).abs().max()),
                reason_max=max(float((v[:,4:]-out['base'][:,4:]).abs().max()) for v in out.values()))
    print('PRECHECK_DELTAS',record,flush=True)
    require(torch.equal(out['base'],out['temperature']) and torch.equal(out['geometry'],out['visual']) and
            all(torch.equal(v[:,4:],out['base'][:,4:]) for v in out.values()),'Wrong paired initialization')
    return record


def gradient_paths(nets):
    a=nets['visual'].a
    p=[nets['temperature'].a.temp,nets['geometry'].a.null_loc,a.track.temp,a.beta,a.threshold,
       a.null_loc,a.null_query,a.null_layers]
    return torch.stack([q.grad.norm() for q in p])


@torch.no_grad()
def predict(nets,raw,constant=None):
    fields={k:net(raw) for k,net in nets.items()}
    out={k:v['z'] for k,v in fields.items()}
    # Sufficient statistics to cut individual unary terms without storing image features.
    for key in ('base','visual'):
        net=nets[key]
        r=out[key][:,4:].contiguous()
        centered=torch.tanh(.5*(r-net.prior[4:].logit()))
        out[key+'_bridge']=centered@(net.signs*F.softplus(net.factor)).T
        out[key+'_energy']=fields[key]['energy']
        if key=='base':
            out['terms']=centered[:,None,:]*(net.signs*F.softplus(net.factor))[None,:,:]
            a,_,_=net.a(raw.flatten(1,2),net.geo)
            out['unary']=a[:,:4]+a[:,4:]@net.residual.T
    require(all(torch.equal(out[k][:,4:],out['base'][:,4:]) for k in ARMS),'Reason drift')
    for key in ('geometry','visual'):
        out.update({key+'_'+label:v for label,v in nets[key].a.observed.items()})
    track=nets['visual'].a
    try:
        track.constant=constant
        for which in ['unit','linear']+(['constant'] if constant is not None else []):
            track.mode=which
            alt=nets['visual'](raw)['z']
            require(torch.equal(alt[:,4:],out['visual'][:,4:]),'Intervention mutated reasons')
            out[which]=alt[:,:4]
    finally:
        track.mode='live'
        track.constant=None
    return out


@torch.no_grad()
def evaluate(root,tag,nets,backbone,ref,images,ds,idx,groups,parent,constant):
    from fate_oia.engine.ci26_base import truth,log
    from fate_oia.engine.ci27_replay import atomic_npz
    from fate_oia.engine.train_ci26 import check_batch_names
    nets.eval()
    names=[ds.samples[i].file_name for i in idx]
    data,pos={},0
    for batch in images.order(idx):
        n=check_batch_names([batch],names,pos)
        raw=backbone(batch['image'].cuda(non_blocking=True),ref)['reg12']
        out=predict(nets,raw,constant)
        out['y']=truth(batch).bool()
        for k,v in out.items():
            data.setdefault(k,[]).append(v.cpu().numpy())
        pos+=n
        if pos%900==0 or pos==len(names):
            log(root,'eval',n=pos,tag=tag)
    arr={k:np.concatenate(v) for k,v in data.items()}
    arr.update(idx=np.array(idx),group=groups[idx],names=np.array(names))
    with np.load(parent/(tag+'.npz'),allow_pickle=False) as refset:
        require(pos==len(names) and all(np.array_equal(arr[k],refset[k]) for k in ('idx','group','names','y')) and
                np.array_equal(arr['base'],refset['reg12']),'Archived reference mismatch on '+tag)
    require(all(np.isfinite(v).all() for k,v in arr.items() if k!='names'),'Nonfinite prediction')
    if tag=='cal':
        constant=float(arr['visual_vmean'].mean(dtype=np.float64))
    code=atomic_npz(root/(tag+'.npz'),**arr)
    log(root,'paired',tag=tag,n=pos,exact=True,constant=constant)
    return code,constant


def run(root,paths,scout,permit,resume):
    from fate_oia.engine.ci26_base import OrderedImages,atomic,digest_state,file_sha256,load,log,object_sha256,truth
    from fate_oia.engine.train_ci26 import shuffled,check_batch_names,verify_space
    screen=read(Path('../ci28_scout01/COMPLETE.json'))
    gate=read(permit)
    scout_mod=load_module(scout)
    require(gate['allow_screen'] and not gate['veto1'] and not gate['veto2'] and gate['n']==1312 and
            gate['identity']==screen['identity'] and screen['exact'] and not screen['test'] and
            gate['hash']==screen['files']['cal']==file_sha256(Path('../ci28_scout01/cal.npz')) and
            file_sha256(scout)==read(Path('../ci28_scout01/manifest.json'))['script'],'No matching calibration approval')
    parent,tm,te,deps,mods,cfg,opt,ds,backbone,prior,groups,fit,cal,outer=scout_mod.context(paths)
    d,ex,ref,trunk=mods
    nets,optim=build(prior['reg12'])
    del prior
    check_init=digest_state(nets['base'].state_dict())
    require(check_init==tm['initial'][1] and len(fit)==11646 and len(cal)==1312 and len(outer)==3124,'Pilot source')
    m=dict(source=tm['source'],scan=tm['scan'],script=file_sha256(Path(__file__)),scout=file_sha256(scout),
           parent=tm['identity'],modules=deps,design=DESIGN,seed=SEED,steps=STEPS,epochs=4,params=PARAMS,
           test=False,feature_cache=False,initial=check_init,backbone=tm['backbone'],weight_sha=tm['weight_sha'],
           batch=30,fit=11646,cal=1312,outer=3124,split=tm['split'],permit=file_sha256(permit),precheck=gate['identity'])
    m['identity']=object_sha256(m)
    verify_space(root,opt)
    start=0
    last=root/'last.pth'
    if resume:
        require(read(root/'manifest.json')==m and not (root/'COMPLETE.json').exists(),'Changed protocol')
        if last.exists():
            ck=load(last)
            require(ck['identity']==m['identity'] and 0<ck['step']<=4*STEPS,'Invalid journal')
            start=ck['step']
            nets.load_state_dict(ck['nets'])
            optim.load_state_dict(ck['optimizer'])
            del ck
            log(root,'resume',step=start)
    else:
        atomic(root/'manifest.json',m)
        log(root,'init',identity=m['identity'],params=PARAMS)
    reps=[json.loads(row) for row in (parent/'events.jsonl').read_bytes().splitlines() if b'"event":"coverage"' in row]
    require(len(reps)==4,'Missing matched training order')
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
                deltas=common(nets,raw)
                log(root,'preflight',exact=True,n=n,deltas=deltas)
            lr,diag=trunk.step(d,ex,nets,optim,{k:raw for k in nets},truth(batch).cuda(),t)
            pos+=n
            if j%60==0 or pos==len(order):
                g=gradient_paths(nets)
                require(torch.isfinite(g).all() and (g[:7]>0).all() and (t==1 or g[7]>0) and
                        all(torch.isfinite(v).all() and (v>0).all() for v in diag.values()),'Inactive branch')
                log(root,'update',epoch=ep+1,n=pos,step=t,lr=lr,diag={k:v.tolist() for k,v in diag.items()},
                    gradient=g.tolist(),peak_mib=torch.cuda.max_memory_reserved()//2**20)
            del raw
            if pos==len(fit):
                hashes={k:digest_state(v.state_dict()) for k,v in nets.items()}
                require(object_sha256(order)==reps[ep]['order'] and len(set(hashes.values()))==4 and
                        hashes['base']==reps[ep]['weights']['reg12'],'Baseline training drift')
                log(root,'coverage',n=pos,step=t,epoch=ep+1,order=reps[ep]['order'],weights=hashes)
            if t==1 or j%100==99 or pos==len(fit):
                verify_space(root,opt)
                atomic(last,dict(identity=m['identity'],nets=nets.state_dict(),optimizer=optim.state_dict(),step=t))
        require(pos==len(fit),'Coverage')
    weights=digest_state(nets.state_dict())
    ck=load(last)
    require(ck['identity']==m['identity'] and ck['step']==4*STEPS and digest_state(ck['nets'])==weights,'Journal drift')
    nets.load_state_dict(ck['nets'])
    del ck
    seen=shuffled(fit,SEED+101)[:len(cal)]
    files,constant={},None
    for tag,idx in [('cal',cal),('seen',seen),('outer',outer)]:
        files[tag],constant=evaluate(root,tag,nets,backbone,ref,loader,ds,idx,groups,parent,constant)
    require(digest_state(nets.state_dict())==weights and digest_state(backbone.state_dict())==te['backbone'],
            'Evaluation changed weights')
    atomic(root/'COMPLETE.json',dict(identity=m['identity'],test=False,steps=4*STEPS,n=len(outer),weights=weights,
           constant=constant,files=files,checkpoint=file_sha256(last)))
    log(root,'complete',n=len(outer),steps=4*STEPS,weights=weights)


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
