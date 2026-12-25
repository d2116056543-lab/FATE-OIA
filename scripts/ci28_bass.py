"""Single-stage local readouts versus the original 8+8 under the same RGB field."""
import argparse
import copy
import importlib.util
import json
import math
from pathlib import Path
from types import MethodType

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


SEED, STEPS = 282113, 389
ARMS=('dense','fixed','constant','dynamic')
DESIGN=dict(arms=list(ARMS), width=48, budget=16, threshold=1., slope=-2., mass_penalty=.1,
            rank=.2, lr=.00075, wd=.03, local_start=2, test=False, mirror=False, depth=[3,7,12],
            protocol='paired train-side screen only; no cut selection on holdout, no SWA, epoch four')


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def read(p):
    return json.loads(p.read_bytes())


def module(p,name):
    spec=importlib.util.spec_from_file_location(name,p)
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


class Track(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.proj=nn.Linear(1152,48,bias=False)
        self.sketch=nn.Linear(48,96,bias=False)
        self.cell=nn.Sequential(nn.Linear(150,96),nn.GELU(),nn.Linear(96,48),nn.LayerNorm(48))
        self.key=nn.Linear(48,48,bias=False)
        self.query=nn.Linear(25,n*48)
        self.value=nn.Sequential(nn.Linear(48,48),nn.GELU(),nn.Linear(48,n,bias=False))
        self.threshold=nn.Parameter(torch.full((n,1),DESIGN['threshold']))
        self.slope=nn.Parameter(torch.full((n,1),DESIGN['slope']))
        self.amplitude=nn.Parameter(torch.full((2,n),-2.))

    def features(self,raw,geo):
        u=self.proj(raw.detach())
        mu=u.mean(2)
        diff=u-mu[:,:,None]
        std=(diff.square().mean(2)+1.e-6).sqrt()
        p,q=self.sketch(diff).chunk(2,-1)
        code=torch.cat((mu-mu.mean(1,keepdim=True),std,(p*q).mean(2),geo.expand(len(raw),-1,-1)),-1)
        return self.cell(code)

    def forward(self,raw,geo,global_z,margin,mode):
        f=self.features(raw,geo)
        query=self.query(global_z.detach().tanh()).reshape(len(raw),-1,48)
        score=query@self.key(f).transpose(1,2)/math.sqrt(48.)
        score=F.layer_norm(score,(144,))
        value=self.value(f).transpose(1,2)
        if mode=='dense':
            gate=score.softmax(-1)*16.
        elif mode=='fixed':
            mask=torch.zeros_like(score).scatter(2,score.topk(16,-1).indices,1.)
            gate=mask*score.sigmoid()
        else:
            shift=F.softplus(self.slope)*margin.detach().unsqueeze(-1) if mode=='dynamic' else 0.
            r=F.relu(score-self.threshold-shift)
            gate=r/(1.+r)
        return gate,value

    def aggregate(self,g,v,mode):
        pos,neg=F.softplus(self.amplitude).unbind(0)
        if mode=='dense':
            return .5*(pos+neg)*(g*v).sum(-1)
        return pos*torch.log1p((g*v.relu()).sum(-1))-neg*torch.log1p((g*(-v).relu()).sum(-1))


class SignedField(nn.Module):
    def __init__(self,head):
        super().__init__()
        self.a,self.r=Track(4),Track(21)
        self.register_buffer('geo',head.geo.detach().view(144,25,6).mean(1).clone())
        self.register_buffer('prior',head.prior.detach().clone())
        self.register_buffer('states',head.states.detach().clone())

    def forward(self,raw,z,mode):
        require(mode in ARMS,'Unknown readout')
        margin=(z.detach()-self.prior.logit()).abs()
        a=self.a(raw,self.geo,z,margin[:,:4],mode)
        r=self.r(raw,self.geo,z,margin[:,4:],mode)
        return tuple(torch.cat(v,1) for v in zip(a,r))

    def predict(self,d,x,gate,value,mode):
        da=self.a.aggregate(gate[:,:4],value[:,:4],mode)
        dr=self.r.aggregate(gate[:,4:],value[:,4:],mode)
        energy=x['energy'].detach()+da@self.states.T
        z=torch.cat((d.marginal(energy,self.states),x['z'][:,4:].detach()+dr),1)
        return dict(energy=energy,z=z)


def build(d,ex,ref,st,spec,device):
    torch.manual_seed(SEED)
    counts=np.asarray(spec['counts'])
    old=d.build(ex,None,torch.tensor(spec['priors'],dtype=torch.float32),
                torch.tensor(counts/counts.sum(),dtype=torch.float32),ref.polarities())['route']
    old['reader'].a.content=MethodType(st.stable_content,old['reader'].a)
    fresh=SignedField(old['field'])
    nets=nn.ModuleDict({'old':old,**{k:copy.deepcopy(fresh) for k in ARMS}}).to(device)
    return nets,torch.optim.AdamW(nets.parameters(),lr=DESIGN['lr'],weight_decay=DESIGN['wd'])


def step(mods,nets,optim,raw,y,group,t):
    d,ex,ref=mods[:3]
    frac=t/(STEPS*4)
    lr=.00075*min(1.,frac/.08)*(.55+.45*math.cos(math.pi*max(0.,frac-.08)/.92))
    optim.param_groups[0]['lr']=lr
    optim.zero_grad(set_to_none=True)
    old=nets['old']
    with torch.no_grad():
        x=old['field'](raw)
        donor=ref.nearest(x['z'].sigmoid(),group)
        noise=-torch.empty(len(raw),144,device=raw.device).exponential_(
            generator=torch.Generator(device=raw.device).manual_seed(SEED+99000+t)).log()
    epoch=(t-1)//STEPS
    loss,_=d.train(ex,'route',old,raw,raw.mean(2),y,donor,noise,epoch,t in (1,390))
    loss.backward()
    norms=[nn.utils.clip_grad_norm_(v,1.,error_if_nonfinite=True) for v in d.buckets(old)]
    diag={'old':torch.stack([loss.detach(),*norms])}
    if epoch:
        for name in ARMS:
            net=nets[name]
            g,v=net(raw,x['z'],name)
            pred=net.predict(d,x,g,v,name)
            task=d.losses(pred,y,net.prior)[0].mean()+.2*ex.ranking(pred['z'],y,focus=x['z'])
            mass=g.mean(-1)
            penalty=.1*(F.relu(mass-16./144.).mean()+.1*mass.mean()) if name in ('dynamic','constant') else 0.
            if t==390:
                refs=[net.a.key.weight,net.r.key.weight]
                grad=torch.autograd.grad(task,refs,retain_graph=True)
                require(all(k.norm()>0 for k in grad),'Task does not reach address')
                leak=torch.autograd.grad(pred['energy'].sum(),refs[1],retain_graph=True,allow_unused=True)[0]
                require(leak is None or not leak.any(),'Action crossed into the reason branch')
            (task+penalty).backward()
            ns=[nn.utils.clip_grad_norm_(a.parameters(),1.,error_if_nonfinite=True) for a in (net.a,net.r)]
            diag[name]=torch.stack([task.detach(),*ns,g.detach().sum(-1).mean(),(g>0).float().sum(-1).mean(),
                                   net.a.key.weight.grad.norm(),net.r.key.weight.grad.norm()])
    optim.step()
    return lr,diag


def permute(g,seed):
    # A random single cycle in each image moves every location while preserving the entire gate histogram.
    rng=torch.Generator(device=g.device).manual_seed(seed)
    p=torch.rand(len(g),144,device=g.device,generator=rng).argsort(1)
    ids=torch.zeros_like(p).scatter(1,p,p.roll(1,1))
    return g.gather(2,ids[:,None,:].expand_as(g))


@torch.no_grad()
def predict(mods,nets,raw,group,seed):
    d,ex,ref,full=mods
    net=nets['old']
    x=net['field'](raw)
    orig=full.predict(d,ex,net,raw,True)
    require(torch.equal(x['z'],orig['global_z']),'Global read changed')
    out={k:orig[k] for k in ('z','first','prior','no_route','global_z')}
    for name in ARMS:
        head=nets[name]
        g,v=head(raw,x['z'],name)
        out[name]=head.predict(d,x,g,v,name)['z']
        out[name+'_k']=(g>0).sum(2).byte()
        out[name+'_mass']=g.sum(2)
        out[name+'_union']=(g>0).any(1).sum(1).byte()
        if name=='dynamic':
            donor=ref.nearest(x['z'].sigmoid(),group)
            require(not (group==group[donor]).any(),'Invalid donor')
            out['donor_group']=group[donor]
            out['donor_idx']=donor
            wrong=permute(g,seed)
            require(torch.equal(wrong.sort(-1).values,g.sort(-1).values),'Gate permutation drift')
            out['misplaced']=head.predict(d,x,wrong,v,name)['z']
            out['foreign']=head.predict(d,x,g,v[donor],name)['z']
            out['no_margin']=head.predict(d,x,head(raw,x['z'],'constant')[0],v,name)['z']
            null=head.predict(d,x,torch.zeros_like(g),v,name)['z']
            require(torch.equal(null,x['z']),'Nonzero output without evidence')
    return out


@torch.no_grad()
def bench(mods,nets,raw):
    d,ex,_,_=mods
    old=nets['old']
    field=old['field'](raw)
    head=nets['dynamic']
    def original():
        a=old['reader']
        i=field['foot'].topk(8,1).indices
        first=a.update(field,a.content(ex.pick(raw,i)),0)
        needs=a.demand_state(field,first,first['null'])
        j=a.choose(field,raw.mean(2),i,needs,1.)[0].topk(8,1).indices
        return a.update(first,a.content(ex.pick(raw,j)),1,1.+0.*needs)['z']
    def fresh():
        gate,value=head(raw,field['z'],'dynamic')
        return head.predict(d,field,gate,value,'dynamic')['z']
    ref=d.plan(ex,old,raw,raw.mean(2),1.,0.)[-1]['z']
    require(len(raw)==64 and torch.equal(original(),ref),'Timing path mismatch')
    stats={'old':[],'dynamic':[]}
    todo=[('old',original),('dynamic',fresh)]
    for j in range(35):
        for k,fn in (todo if j%2 else todo[::-1]):
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            a.record()
            result=fn()
            b.record()
            b.synchronize()
            if j>=5:
                stats[k].append(a.elapsed_time(b))
            require(torch.isfinite(result).all(),'Nonfinite timed output')
    return stats


@torch.no_grad()
def evaluate(root,tag,mods,nets,backbone,loader,ds,idx,groups,parent):
    from fate_oia.engine.ci26_base import log,truth
    from fate_oia.engine.ci27_replay import atomic_npz
    from fate_oia.engine.train_ci26 import check_batch_names
    nets.eval()
    names=[ds.samples[i].file_name for i in idx]
    pos,data=0,{}
    for batch in loader.order(idx):
        n=check_batch_names([batch],names,pos)
        raw=backbone(batch['image'].cuda(non_blocking=True),mods[2])['reg12']
        grp=torch.as_tensor(groups[idx[pos:pos+n]],device='cuda')
        out=predict(mods,nets,raw,grp,SEED+991+pos)
        out['y']=truth(batch).bool()
        for k,v in out.items():
            data.setdefault(k,[]).append(v.cpu().numpy())
        pos+=n
        if pos%900==0 or pos==len(idx):
            log(root,'eval',tag=tag,n=pos)
        del raw
    arr={k:np.concatenate(v) for k,v in data.items()}
    arr.update(idx=np.array(idx),group=groups[idx],names=np.array(names))
    with np.load(parent/(tag+'.npz'),allow_pickle=False) as previous:
        require(pos==len(idx) and all(np.array_equal(arr[k],previous[k]) for k in ('idx','group','names','y')) and
                np.array_equal(arr['global_z'],previous['reg12']),'Global prediction mismatch on '+tag)
    require(all(np.isfinite(v).all() for k,v in arr.items() if k!='names'),'Nonfinite prediction')
    digest=atomic_npz(root/(tag+'.npz'),**arr)
    log(root,'paired',tag=tag,n=pos,exact=True)
    return digest


def run(root,paths,scout,full,saturation,resume):
    from fate_oia.engine.ci26_base import OrderedImages,atomic,digest_state,file_sha256,load,log,object_sha256,truth
    from fate_oia.engine.train_ci26 import shuffled,check_batch_names,verify_space
    helper=module(scout,'scout')
    parent,tm,te,deps,parts,cfg,opt,ds,backbone,prior,groups,fit,cal,outer=helper.context(paths)
    d,ex,ref,_=parts
    deps.update(full=file_sha256(full),saturation=file_sha256(saturation),scout=file_sha256(scout))
    base=read(Path('../ci28_full01/manifest.json'))
    require(base['script']==deps['full'] and base['saturation']==deps['saturation'] and
            deps['scout']==read(Path('../ci28_scout01/manifest.json'))['script'],'Driver drift')
    mods=(d,ex,ref,module(full,'full'))
    spec=read(Path('../ci28_exchange01/manifest.json'))
    nets,optim=build(d,ex,ref,module(saturation,'stable'),spec,'cuda')
    del prior
    initial=digest_state(nets['old']['field'].state_dict())
    initial_local=digest_state(nets['dynamic'].state_dict())
    require(initial==tm['initial'][1] and all(digest_state(nets[k].state_dict())==initial_local for k in ARMS)
            and [len(q) for q in (fit,cal,outer)]==[11646,1312,3124],'Initial pairing failed')
    params={k:sum(p.numel() for p in v.parameters()) for k,v in nets.items()}
    m=dict(source=tm['source'],scan=tm['scan'],script=file_sha256(Path(__file__)),parent=tm['identity'],
           modules=deps,design=DESIGN,seed=SEED,steps=STEPS,epochs=4,params=params,test=False,feature_cache=False,
           initial=initial,initial_local=initial_local,backbone=tm['backbone'],weight_sha=tm['weight_sha'],
           batch=30,fit=11646,cal=1312,outer=3124,split=tm['split'])
    m['identity']=object_sha256(m)
    verify_space(root,opt)
    refs=[json.loads(row) for row in (parent/'events.jsonl').read_bytes().splitlines() if b'"event":"coverage"' in row]
    require(len(refs)==4,'Missing reference')
    loader=OrderedImages(ds,cfg,30,4,SEED)
    start=0
    last=root/'last.pth'
    if resume:
        require(read(root/'manifest.json')==m and not (root/'COMPLETE.json').exists(),'Invalid resume')
        if last.exists():
            ck=load(last)
            require(ck['identity']==m['identity'] and 0<ck['step']<=4*STEPS,'Wrong checkpoint')
            start=ck['step']
            nets.load_state_dict(ck['nets'])
            optim.load_state_dict(ck['optimizer'])
            del ck
            log(root,'resume',step=start)
    else:
        atomic(root/'manifest.json',m)
        log(root,'init',identity=m['identity'],params=params)
    for ep in range(start//STEPS,4):
        order=shuffled(fit,SEED+ep+1)
        names=[ds.samples[i].file_name for i in order]
        pos=max(0,(start-ep*STEPS)*30)
        nets.train()
        for j,batch in enumerate(loader.order(order[pos:]),pos//30):
            t=ep*STEPS+j+1
            n=check_batch_names([batch],names,pos)
            raw=backbone(batch['image'].cuda(non_blocking=True),ref)['reg12']
            group=torch.as_tensor(groups[order[pos:pos+n]],device='cuda')
            if t==1:
                z=predict(mods,nets,raw,group,SEED)
                require(torch.all(z['fixed_k']==16) and (z['dynamic_k']>0).any() and
                        not torch.equal(z['misplaced'],z['dynamic']),'No address effect')
                log(root,'preflight',n=n,exact=True,active=float(z['dynamic_k'].float().mean()))
                del z
            lr,diag=step(mods,nets,optim,raw,truth(batch).cuda(),group,t)
            pos+=n
            if j%60==0 or pos==len(order):
                require(all(torch.isfinite(q).all() for q in diag.values()),'Non-finite step')
                log(root,'update',epoch=ep+1,n=pos,step=t,lr=lr,diag={k:v.tolist() for k,v in diag.items()},
                    peak_mib=torch.cuda.max_memory_reserved()//2**20)
            del raw
            if pos==len(fit):
                h=digest_state(nets['old']['field'].state_dict())
                weights={k:digest_state(v.state_dict()) for k,v in nets.items()}
                require(h==refs[ep]['weights']['reg12'] and refs[ep]['order']==object_sha256(order),
                        'Baseline training drift')
                log(root,'coverage',n=pos,step=t,epoch=ep+1,order=refs[ep]['order'],weights=weights,field=h)
            if t==1 or j%100==99 or pos==len(fit):
                verify_space(root,opt)
                atomic(last,dict(identity=m['identity'],nets=nets.state_dict(),optimizer=optim.state_dict(),step=t))
        require(pos==len(fit),'Coverage loss')
    weights=digest_state(nets.state_dict())
    ck=load(last)
    require(ck['identity']==m['identity'] and ck['step']==1556 and digest_state(ck['nets'])==weights,'Journal drift')
    nets.load_state_dict(ck['nets'])
    del ck
    nets.eval()
    # Re-read a single real batch for timing; only elapsed times are serialized.
    chunks=[backbone(b['image'].cuda(),ref)['reg12'] for b in loader.order(cal[:64])]
    timing=bench(mods,nets,torch.cat(chunks))
    del chunks
    log(root,'timing',n=64,median_ms={k:float(np.median(v)) for k,v in timing.items()})
    seen=shuffled(fit,SEED+101)[:len(cal)]
    files={k:evaluate(root,k,mods,nets,backbone,loader,ds,ix,groups,parent)
           for k,ix in [('cal',cal),('seen',seen),('outer',outer)]}
    require(digest_state(nets.state_dict())==weights and digest_state(backbone.state_dict())==te['backbone'],'Weights changed')
    atomic(root/'COMPLETE.json',dict(identity=m['identity'],test=False,steps=1556,n=3124,weights=weights,
           timing=timing,files=files,checkpoint=file_sha256(last)))
    log(root,'complete',n=3124,steps=1556,weights=weights)


if __name__=='__main__':
    import msvcrt
    parser=argparse.ArgumentParser()
    for k in ('root','scout','full','saturation','source','exchange','addon','trunk'):
        parser.add_argument('--'+k,required=True,type=Path)
    parser.add_argument('--resume',action='store_true')
    args=vars(parser.parse_args())
    root,resume=args.pop('root'),args.pop('resume')
    scout,full,st=[args.pop(k) for k in ('scout','full','saturation')]
    root.mkdir(exist_ok=resume)
    with (root/'lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            run(root,args,scout,full,st,resume)
        except Exception as exc:
            from fate_oia.engine.ci26_base import log
            log(root,'failed',error=type(exc).__name__,message=str(exc)[:550])
            raise
