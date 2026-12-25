"""Source-disjoint representation audit. One RGB input; no feature export or paired inference."""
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


ARMS=('flat','area','transfer')
DESIGN=dict(width=192,prototypes=[4,2],temperatures=[.5,8.],neighbors=['3x3','1x9','9x1'],
    style_mix=.5,style_amount=.35,rank=.20,contrast=.035,geometry=.10,equivariance=.02,
    margin=.015,negative='most similar frozen scene with opposite label',
    control='same common position basis, read heads, seed, order and parameter count; channel vs spatial mixing',
    schedule='one common no-aux epoch; transfer ramps over second epoch, then full',
    scope='train-side representation pilot, not an active retrieval or deployment score')


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def read(p):
    return json.loads(p.read_bytes())


def load_module(p,name):
    spec=importlib.util.spec_from_file_location(name,p)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def grid(raw):
    require(raw.shape[1:]==(144,25,1152),'Expected 144 groups, each 5x5')
    return raw.view(len(raw),9,16,5,5,1152).transpose(2,3).reshape(len(raw),45,80,1152)


def coordinates():
    y,x=torch.meshgrid(torch.linspace(-1,1,45),torch.linspace(-1,1,80),indexing='ij')
    r=torch.sqrt(x*x+(1-y).square()+.01)
    return torch.stack((x,y,x.abs(),x*y,x.square(),y.square(),r,x/r,(1-y)/r,
                        torch.tanh(3.*y),x/(1.+y.abs()),torch.ones_like(y)),dim=-1)


def prepare(raw):
    x=grid(raw.float())
    # Normalize the three levels independently. IN and appearance leave different paths.
    return F.layer_norm(x.view(len(raw),45,80,3,384),(384,)).flatten(-2)


def perturb(x,donor,amount,beta):
    shallow=x[...,:768]
    var,mu=torch.var_mean(shallow,dim=(1,2),unbiased=False,keepdim=True)
    std=(var+1.e-5).sqrt()
    normalized=(shallow-mu)/std
    absolute=shallow
    if donor is not None:
        alpha=amount.view(-1,1,1,1)
        a=normalized[...,:384]*std[...,:384].lerp(std[donor,...,:384],alpha)
        a=a+mu[...,:384].lerp(mu[donor,...,:384],alpha)
        absolute=torch.cat((a,shallow[...,384:]),-1)
    y=absolute+beta*(normalized-absolute)
    return torch.cat((y,x[...,768:]),-1)


class SpatialBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm=nn.LayerNorm(192)
        self.kernel=nn.Parameter(torch.randn(192,9)/3.)
        self.mix=nn.Linear(192,192,bias=False)
        self.gamma=nn.Parameter(torch.zeros(192))
        channels=(torch.arange(192)[:,None]+torch.arange(-4,5)[None])%192
        self.register_buffer('channels',channels)

    def forward(self,x,spatial):
        q=self.norm(x)
        if spatial:
            a,b,c=q.permute(0,3,1,2).chunk(3,dim=1)
            a=a-F.avg_pool2d(a,5,stride=1,padding=2,count_include_pad=False)
            vals=[]
            for inp,k,(h,w) in zip((a,b,c),self.kernel.chunk(3),[(3,3),(1,9),(9,1)]):
                vals.append(F.conv2d(inp,k.reshape(64,1,h,w),padding=(h//2,w//2),groups=64))
            z=torch.cat(vals,1).permute(0,2,3,1)
        else:
            # Exactly nine learned taps per output channel; no neighboring positions in this arm.
            mat=self.kernel.new_zeros(192,192).scatter(1,self.channels,self.kernel)
            z=F.linear(q,mat)
        return x+self.gamma*self.mix(F.gelu(z))


class Prototypes(nn.Module):
    def __init__(self,n,p):
        super().__init__()
        self.n,self.p=n,p
        self.key=nn.Linear(192,48,bias=False)
        self.value=nn.Linear(192,96,bias=False)
        self.q=nn.Parameter(torch.randn(n*p,48))
        self.temp=nn.Parameter(torch.full((n*p,),1.))
        self.empty=nn.Parameter(torch.full((n*p,),-1.5))
        self.weight=nn.Parameter(torch.randn(n,p,96)*.04)

    def forward(self,h):
        keys=F.normalize(self.key(h).float(),dim=-1)
        q=F.normalize(self.q,dim=-1)
        kappa=.5+7.5*self.temp.sigmoid()
        s=(keys@q.T).transpose(1,2)*kappa[:,None]
        # Account for 3,600 keys. RMS normalization alone is not a unit-vector dot product.
        empty=self.empty+math.log(h.size(1))
        a=torch.cat((s,empty[None,:,None].expand(len(h),-1,1)),2).softmax(-1)
        null=a[:,:,-1]
        value=self.value(h)
        v=(a[:,:,:-1]@value).float()
        evidence=F.layer_norm(v,(96,))*(1.-null[...,None])
        evidence=evidence.reshape(len(h),self.n,self.p,96)
        z=(evidence*self.weight).sum(-1)
        comb=z.softmax(2)
        e=(evidence*comb[...,None]).sum(2)
        return torch.logsumexp(z,dim=2)-math.log(self.p),e,null


class Field(nn.Module):
    def __init__(self,prior,freq,signs):
        super().__init__()
        self.register_buffer('prior',prior)
        self.register_buffer('geo',coordinates())
        self.register_buffer('signs',signs)
        states=((torch.arange(16)[:,None]>>torch.arange(4))&1).float()
        self.register_buffer('states',states)
        i,j=torch.triu_indices(4,4,1)
        self.register_buffer('cross',states[:,i]*states[:,j])
        self.style=nn.Parameter(torch.zeros(768))
        self.proj=nn.Linear(1152,192,bias=False)
        self.bias2d=nn.Linear(12,192,bias=False)
        self.blocks=nn.ModuleList([SpatialBlock(),SpatialBlock()])
        self.norm=nn.LayerNorm(192)
        self.a=Prototypes(8,4)
        self.r=Prototypes(21,2)
        self.bias=nn.Parameter(prior[4:].logit())
        self.factor=nn.Parameter(torch.full((4,21),-1.5))
        self.combos=nn.Parameter(freq.log())
        self.residual=nn.Parameter(torch.eye(4)*.25)
        self.pairs=nn.Linear(96,6)

    def project(self,x,tag,scale,donor=None,amount=None):
        if tag=='transfer' and scale>0:
            # Keep a path for absolute photometry; avoid mixing statistics only to normalize them away.
            beta=.5*scale*self.style.sigmoid()
            x=perturb(x,donor,amount,beta)
        return self.proj(x)

    def encode(self,v,spatial):
        h=v+self.bias2d(self.geo)
        for block in self.blocks:
            h=block(h,spatial)
        return self.norm(h)

    def readout(self,ex,h):
        flat=h.flatten(1,2)
        act,ea,na=self.a(flat)
        r,er,nr=self.r(flat)
        r=r+self.bias
        vis=act[:,:4]+act[:,4:]@self.residual.T
        support=ex.centered(r.detach(),self.prior)@(self.signs*F.softplus(self.factor)).T
        main=vis@self.states.T+self.pairs(ea[:,:4].mean(1))@self.cross.T+self.combos
        energy=main+support@self.states.T
        return dict(z=torch.cat((ex.act_logits(energy,self.states),r),1),energy=energy,
                    no_link=ex.act_logits(main,self.states),e=torch.cat((ea[:,:4],er),1),
                    na=na,nr=nr)


def scramble(v,perm):
    b=len(v)
    cells=v.view(b,9,5,16,5,192).transpose(2,3).reshape(b,144,5,5,192)
    mixed=cells[torch.arange(b,device=v.device)[:,None],perm]
    return mixed.view(b,9,16,5,5,192).transpose(2,3).reshape_as(v)


def negatives(x,y,group):
    scene=F.normalize(x[...,768:].mean((1,2)),dim=-1)
    near=scene@scene.T
    different=group[:,None]!=group[None,:]
    yes=y.bool()
    pos=yes[:,None,:]&yes[None,:,:]&different[:,:,None]
    neg=yes[:,None,:]&~yes[None,:,:]
    closest=near[:,:,None].masked_fill(~neg,-torch.inf).argmax(1)
    return pos,closest,pos.any(1)&neg.any(1)


def align(e,context):
    pos,idx,valid=context
    z=F.normalize(e,dim=-1).transpose(0,1)
    sim=(z@z.transpose(1,2)).permute(1,2,0)
    good=(sim*pos).sum(1)/pos.sum(1).clamp_min(1)
    bad=sim.gather(1,idx[:,None]).squeeze(1)
    loss=(F.softplus((bad-good+.1)/.15)*valid).sum(0)/valid.sum(0).clamp_min(1)
    return .5*(loss[:4].mean()+loss[4:].mean())


def random_plan(x,group,seed):
    gen=torch.Generator(device=x.device).manual_seed(seed)
    def draw(*shape):
        return torch.rand(*shape,device=x.device,generator=gen)
    b=len(x)
    donor=draw(b,b).masked_fill(group[:,None]==group[None,:],-1.).argmax(1)
    require((group!=group[donor]).all(),'No different source for appearance intervention')
    perm=draw(b,144).argsort(1)
    amount=(draw(b)<DESIGN['style_mix']).float()*DESIGN['style_amount']
    return donor,amount,perm


def objective(model,tag,ex,d,x,y,context,random,scale):
    donor,amount,perm=random
    v=model.project(x,tag,scale,donor,amount*scale)
    h=model.encode(v,tag!='flat')
    pred=model.readout(ex,h)
    per=d.losses(pred,y,model.prior)[0]
    loss=per.mean()+DESIGN['rank']*ex.ranking(pred['z'],y)
    extra=loss.new_zeros(3)
    if tag=='transfer' and scale>0:
        count=max(1,len(y)//4)
        adv=align(pred['e'],context)
        with torch.no_grad():
            alt=model.encode(scramble(v[:count],perm[:count]),True)
            bad=d.losses(model.readout(ex,alt),y[:count],model.prior)[0]
        # One-sided margin: never optimize for making a scrambled example deliberately worse.
        geom=F.relu(per[:count]-bad+DESIGN['margin']).mean()
        rev=model.encode(v[:count].flip(2),True).flip(2)
        eq=F.smooth_l1_loss(rev[...,:48],h[:count,...,:48].detach())
        extra=torch.stack((adv,geom,eq))
        loss=loss+scale*(DESIGN['contrast']*adv+DESIGN['geometry']*geom+DESIGN['equivariance']*eq)
    return loss,pred,torch.cat((per.detach().mean()[None],extra.detach(),pred['na'].detach().mean()[None],
                                 pred['nr'].detach().mean()[None]))


def clip(model):
    common=[*model.proj.parameters(),*model.bias2d.parameters(),*model.blocks.parameters(),*model.norm.parameters(),model.style]
    reason=[*model.r.parameters(),model.bias]
    skip={id(p) for p in common+reason}
    action=[p for p in model.parameters() if id(p) not in skip]
    return torch.stack([nn.utils.clip_grad_norm_(grp,1.,error_if_nonfinite=True) for grp in (common,action,reason)])


@torch.no_grad()
def check_marginal(pred,states):
    target=pred['z'][:,:4].double().sigmoid()
    legacy=pred['energy'].softmax(1)@states
    # Do not use a second reduced-precision GEMM as an independent probability reference.
    ref=(pred['energy'].double().softmax(1)[:,:,None]*states.double()).sum(1)
    err=(ref-target).abs().max().item()
    require(torch.allclose(ref,target,atol=2.e-6,rtol=1.e-5),f'Bad action marginal: explicit FP64 error {err}')
    return dict(explicit_error=err,legacy_error=float((legacy-target).abs().max()),
                tf32=torch.backends.cuda.matmul.allow_tf32,legacy_pass=torch.allclose(legacy,pred['z'][:,:4].sigmoid(),atol=2.e-6,rtol=1.e-5))


def batch_step(ex,d,models,optimizer,x,y,group,seed,t,steps,check,marginals=None):
    scale=max(0.,min(1.,(t-steps)/steps))
    plan=random_plan(x,group,seed+175000+t)
    ctx=negatives(x,y,group)
    lr=.00075*min(1.,t/(.32*steps))*(.55+.45*math.cos(math.pi*max(0.,t/steps-.32)/3.68))
    optimizer.param_groups[0]['lr']=lr
    optimizer.zero_grad(set_to_none=True)
    diagnostics={}
    prev=None
    for tag,model in models.items():
        loss,pred,diag=objective(model,tag,ex,d,x,y,ctx,plan,scale)
        if check:
            if prev is not None and (t==1 or (tag=='transfer' and scale==0.)):
                require(torch.equal(prev,pred['z']),'Unequal paired start')
            prev=pred['z'].detach()
            audit=check_marginal(pred,model.states)
            if marginals is not None:
                marginals[tag]=audit
            grad=torch.autograd.grad(pred['energy'].square().mean(),[model.r.weight,model.factor],
                                     allow_unused=True,retain_graph=True)
            require(grad[0] is None and grad[1].norm()>0,'Action-to-reason path')
        loss.backward()
        norms=clip(model)
        if check:
            require(torch.isfinite(diag).all() and (norms>0).all() and
                    all(block.gamma.grad.norm()>0 for block in model.blocks),'Gradient or finite check')
            if tag=='transfer' and scale>0:
                require(model.style.grad is not None and model.style.grad.norm()>0 and diag[1]>0,'Transfer inactive')
        diagnostics[tag]=torch.cat((diag,norms))
    optimizer.step()
    return lr,scale,diagnostics,ctx[-1].sum(0)


def lighting(images):
    from fate_oia.transforms import IMAGENET_MEAN,IMAGENET_STD
    mu,sd=IMAGENET_MEAN.to(images),IMAGENET_STD.to(images)
    original=(images*sd+mu).clamp(0.,1.)
    return (.85*original.pow(1.25)-mu)/sd


@torch.no_grad()
def evaluate(root,tag,models,loader,ds,ids,groups,dino,ref,ex,seed):
    from fate_oia.engine.ci26_base import truth,log
    from fate_oia.engine.ci27_replay import atomic_npz
    from fate_oia.engine.train_ci26 import check_batch_names
    names=[ds.samples[i].file_name for i in ids]
    pos,rows=0,{}
    models.eval()
    for step,b in enumerate(loader.order(ids)):
        n=check_batch_names([b],names,pos)
        y=truth(b).bool()
        x=prepare(ref.encode(dino,b))
        rng=torch.Generator(device=x.device).manual_seed(seed+331000+step)
        perm=torch.rand(n,144,device=x.device,generator=rng).argsort(1)
        alt=None
        if tag=='outer':
            alt=prepare(ref.encode(dino,{'image':lighting(b['image'].cuda(non_blocking=True))}))
        output={'y':y}
        for name,model in models.items():
            def run(v):
                return model.readout(ex,model.encode(v,name!='flat'))
            projected=model.project(x,name,1.)
            out=run(projected)
            output[name]=out['z']
            if tag=='outer':
                output[name+'_no_link']=out['no_link']
                output[name+'_scramble']=run(scramble(projected,perm))['z']
                output[name+'_lighting']=run(model.project(alt,name,1.))['z']
                output[name+'_null']=torch.stack((out['na'].mean(1),out['nr'].mean(1)),1)
                if name!='flat':
                    output[name+'_no_spatial']=model.readout(ex,model.norm(projected+model.bias2d(model.geo)))['z']
        for k,v in output.items():
            rows.setdefault(k,[]).append(v.cpu().numpy())
        pos+=n
        if pos%900==0 or pos==len(ids):
            log(root,'eval',tag=tag,n=pos)
    arr={k:np.concatenate(v) for k,v in rows.items()}
    require(pos==len(ids) and all(np.isfinite(v).all() for v in arr.values()),'Non-finite evaluation or missing rows')
    return atomic_npz(root/(tag+'.npz'),idx=np.array(ids),group=groups[ids],names=np.asarray(names),**arr)


def run(root,source,exchange,addon,resume):
    from fate_oia.engine.ci26_base import (OrderedImages,atomic,digest_state,file_sha256,load,log,
        make_base,object_sha256,seed_all,truth)
    from fate_oia.engine.train_ci26 import source_id,shuffled,check_batch_names,verify_space
    from fate_oia.engine.ci27_data import data,load_plan,split_indices
    parent=Path('../ci28_demand02')
    m=read(parent/'manifest.json')
    end=read(parent/'COMPLETE.json')
    scan=Path('../ci27_scan01/data.json')
    require(m['source']==source_id() and m['identity']==end['identity'] and m['scan']==file_sha256(scan)
            and not end['test'] and end['steps']==1556 and m['ref']==file_sha256(source) and
            m['exchange']==file_sha256(exchange) and m['addon']==file_sha256(addon),'Parent or code')
    ex=load_module(exchange,'ex')
    ref=ex.load_source(source)
    d=load_module(addon,'d')
    cfg,opt,ds,_=data()
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    g,split=load_plan(scan,ds)
    groups=np.unique(g,return_inverse=True)[1].reshape(-1)
    fit,cal,outer=split_indices(g,split,4)
    fit=sorted(set(fit)-set(cal))
    outer=shuffled(outer,23275)
    require([object_sha256(v) for v in (fit,cal,outer)]==m['split'],'Split')
    labels=np.asarray([ds.samples[i].action+ds.samples[i].reason for i in fit],np.float32)
    prior=(labels.sum(0)+1)/(len(fit)+2)
    counts=np.bincount((labels[:,:4]@2**np.arange(4)).astype(int),minlength=16)+1
    seed=m['seed']
    batch=30
    steps=math.ceil(len(fit)/batch)
    require(steps==389 and len(fit)==11646 and len(cal)==1312 and len(outer)==3124,'Counts')
    seed_all(seed)
    dino=make_base(cfg,opt).foundation.dino.eval().requires_grad_(False)
    require(digest_state(dino.state_dict())==end['backbone'],'Wrong DINO')
    seed_all(seed)
    initial=Field(torch.tensor(prior,dtype=torch.float32),torch.tensor(counts/counts.sum(),dtype=torch.float32),ref.polarities())
    models=nn.ModuleDict({k:copy.deepcopy(initial) for k in ARMS}).cuda()
    init=[digest_state(net.state_dict()) for net in models.values()]
    require(len(set(init))==1,'Init')
    info=dict(script=file_sha256(Path(__file__)),source=m['source'],ref=m['ref'],exchange=m['exchange'],addon=m['addon'],
              test=False,feature_cache=False,scan=m['scan'],parent=m['identity'],split=m['split'],initial=init,
              seed=seed,batch=batch,steps=steps,epochs=4,fit=len(fit),cal=len(cal),outer=len(outer),design=DESIGN,
              prior=prior.tolist(),counts=counts.tolist(),arms=list(ARMS),selection='epoch 4 only, no official test',
              params=sum(p.numel() for p in initial.parameters()),backbone=end['backbone'],wd=.03,lr=.00075)
    key=object_sha256(info)
    manifest=dict(identity=key,**info)
    ckfile=root/'last.pth'
    verify_space(root,opt)
    if resume:
        require(read(root/'manifest.json')==manifest and not (root/'COMPLETE.json').exists(),'Invalid resume')
    else:
        atomic(root/'manifest.json',manifest)
    optimizer=torch.optim.AdamW(models.parameters(),lr=.00075,weight_decay=.03)
    start=0
    totals=torch.zeros(25,dtype=torch.long,device='cuda')
    if resume and ckfile.exists():
        ck=load(ckfile)
        require(ck['identity']==key,'Wrong checkpoint')
        models.load_state_dict(ck['model'])
        optimizer.load_state_dict(ck['optimizer'])
        totals=ck['totals'].cuda()
        start=ck['step']
        log(root,'resume',step=start)
    else:
        log(root,'init',params=info['params'],identity=key,weights=init)
    loader=OrderedImages(ds,cfg,batch,4,seed)
    for ep in range(start//steps,4):
        models.train()
        ids=shuffled(fit,seed+ep+1)
        names=[ds.samples[i].file_name for i in ids]
        pos=max(0,(start-ep*steps)*batch)
        for j,b in enumerate(loader.order(ids[pos:]),pos//batch):
            n=check_batch_names([b],names,pos)
            t=ep*steps+j+1
            group=torch.as_tensor(groups[ids[pos:pos+n]],device='cuda')
            y=truth(b).cuda()
            x=prepare(ref.encode(dino,b))
            marginals={}
            lr,scale,diag,valid=batch_step(ex,d,models,optimizer,x,y,group,seed,t,steps,j==0,marginals)
            if j==0:
                log(root,'marginal_check',epoch=ep+1,step=t,arms=marginals)
            if scale>0:
                totals+=valid
            pos+=n
            if j%60==0 or pos==len(ids):
                log(root,'update',epoch=ep+1,step=t,n=pos,lr=lr,transfer=scale,
                    diag={k:r.tolist() for k,r in diag.items()},peak_mib=torch.cuda.max_memory_reserved()//2**20)
            if pos==len(ids):
                hashes={k:digest_state(v.state_dict()) for k,v in models.items()}
                require(hashes['flat']!=hashes['area'] and (hashes['area']==hashes['transfer'])==(ep==0),'Pair drift')
                log(root,'coverage',epoch=ep+1,step=t,n=pos,weights=hashes,order=object_sha256(ids),
                    gains={k:[float(z.gamma.detach().abs().mean()) for z in net.blocks] for k,net in models.items()},
                    style=float(models['transfer'].style.detach().abs().mean()))
            if t==1 or j%100==99 or pos==len(ids):
                verify_space(root,opt)
                atomic(ckfile,dict(identity=key,step=t,model=models.state_dict(),optimizer=optimizer.state_dict(),totals=totals))
        require(pos==len(fit),'Incomplete fit')
    last=load(ckfile)
    weights=digest_state(models.state_dict())
    require(last['identity']==key and last['step']==1556 and digest_state(last['model'])==weights,'Last step mismatch')
    models.load_state_dict(last['model'])
    files={k:evaluate(root,k,models,loader,ds,ids,groups,dino,ref,ex,seed) for k,ids in [('cal',cal),('outer',outer)]}
    require(digest_state(models.state_dict())==weights and digest_state(dino.state_dict())==end['backbone'],'Model drift')
    atomic(root/'COMPLETE.json',dict(identity=key,files=files,n=3124,test=False,steps=1556,weights=weights,
        checkpoint=file_sha256(ckfile),backbone=end['backbone'],valid=totals.tolist()))
    log(root,'complete',n=3124,steps=1556,weights=weights)


if __name__=='__main__':
    import msvcrt
    parser=argparse.ArgumentParser()
    for arg in ('root','source','exchange','addon'):
        parser.add_argument('--'+arg,type=Path,required=True)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    args.root.mkdir(exist_ok=args.resume)
    with (args.root/'lock').open('a+b') as fp:
        fp.seek(0)
        msvcrt.locking(fp.fileno(),msvcrt.LK_NBLCK,1)
        try:
            run(**vars(args))
        except Exception as exc:
            from fate_oia.engine.ci26_base import log
            log(args.root,'failed',error=type(exc).__name__,message=str(exc)[:600])
            raise
