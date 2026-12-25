"""Single-frame BDD-OIA: coupled factors with separately trained open/feedback covariance reads."""
import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

def need(ok,msg):
    if not ok:
        raise ValueError(msg)


def select(x,addr):
    return x[torch.arange(len(x),device=x.device)[:,None],addr]


def geometry():
    i=torch.arange(144)
    x=i%16/7.5-1
    y=i//16/4.-1
    return torch.stack([x,y,x.abs(),x*y,x*x,y*y],1)


def reducer(raw):
    # Three layers stay separate. The last axis per coarse cell is a 5x5 neighborhood.
    b=raw.size(0)
    need(raw.shape[1:]==(3,3600,384),'Missing 3/7/11 patch levels')
    return raw.view(b,3,9,5,16,5,384).permute(0,2,4,3,5,1,6).reshape(b,144,25,1152)


def margins(energy,states):
    # Stable log-odds of each action, marginalizing the other three rather than using an argmax.
    joint=energy.float().unsqueeze(2)
    on=torch.logsumexp(joint.masked_fill(states==0,-torch.inf),1)
    off=torch.logsumexp(joint.masked_fill(states==1,-torch.inf),1)
    return on-off


def polarities():
    m=torch.zeros(4,21)
    for i,a,b,s in ((0,0,3,1),(1,3,9,1),(2,9,12,1),(3,12,15,1),(2,15,18,-1),(3,18,21,-1)):
        m[i,a:b]=s
    return m


def pooled(scores,gates):
    return scores[:,:4]+scores[:,25:29]@gates.T


class Coarse(nn.Module):
    def __init__(self,prior,combos):
        super().__init__()
        states=((torch.arange(16)[:,None]>>torch.arange(4))&1).float()
        self.register_buffer('states',states)
        ij=torch.triu_indices(4,4,offset=1)
        self.register_buffer('products',states[:,ij[0]]*states[:,ij[1]])
        self.register_buffer('M',polarities())
        self.register_buffer('geo',geometry())
        self.input=nn.Sequential(nn.LayerNorm(1152),nn.Linear(1152,192))
        self.coords=nn.Linear(6,192,bias=False)
        self.key=nn.Sequential(nn.LayerNorm(192),nn.Linear(192,64,bias=False))
        self.value=nn.Sequential(nn.LayerNorm(192),nn.Linear(192,192),nn.GELU())
        self.query=nn.Parameter(torch.randn(29,64))
        self.weight=nn.Parameter(torch.randn(29,192)*.055)
        self.r_bias=nn.Parameter(prior[4:].logit())
        self.joint_bias=nn.Parameter(combos.log())
        self.open_weight=nn.Parameter(torch.eye(4)*.25)
        self.factor=nn.Parameter(torch.full((4,21),-.5))
        self.interact=nn.Linear(192,6)
        self.norm=nn.LayerNorm(192)
        self.register_buffer('prior',prior)

    def forward(self,avg):
        field=self.input(avg)+self.coords(self.geo)
        keys=self.key(field)
        att=((self.query@keys.transpose(1,2)).float()/(8.*2.5)).softmax(-1)
        nodes=self.norm((att@self.value(field)).float())
        score=(nodes*self.weight).sum(-1)
        r=score[:,4:25]+self.r_bias
        vis=pooled(score,self.open_weight)
        fac=self.M*F.softplus(self.factor)
        rs=(r.sigmoid()-self.prior[4:])@fac.T
        joint=self.interact(nodes[:,:4].mean(1))
        energy=(vis+rs)@self.states.T + joint@self.products.T + self.joint_bias
        a=margins(energy,self.states)
        z=torch.cat((a,r),1)
        # Feedback reads predictions only. The separate visual route stays valid without a listed reason.
        pos=r.sigmoid()@self.M.clamp_min(0).T
        neg=r.sigmoid()@(-self.M).clamp_min(0).T
        tension=torch.minimum(pos,neg)
        gap=r.sigmoid()-(a@self.M).sigmoid()
        p=energy.softmax(1)
        ent=-(p*energy.log_softmax(1)).sum(1,keepdim=True)
        top=energy.topk(2,1).values
        feedback=torch.cat((vis-rs,tension,gap,torch.exp(-z.abs()),ent,top[:,:1]-top[:,1:]),1)
        return dict(z=z,energy=energy,feedback=feedback,att=att,field=field,vis=vis,rs=rs)


class Read(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('M',polarities())
        self.register_buffer('states',((torch.arange(16)[:,None]>>torch.arange(4))&1).float())
        self.query=nn.Parameter(torch.randn(29,64))
        self.feedback=nn.Sequential(nn.Linear(56,64,bias=False),nn.Tanh())
        self.adjust=nn.Linear(64,29*64,bias=False)
        self.prioritize=nn.Linear(64,29,bias=True)
        self.relevance=nn.Linear(192,64,bias=False)
        self.grid_query=nn.Parameter(torch.randn(64)*.1)
        self.proj=nn.Linear(1152,192,bias=False)
        self.null=nn.Parameter(torch.full((29,),math.log(25.)))
        self.out=nn.Linear(128,96,bias=False)
        self.weight=nn.Parameter(torch.randn(29,96)*.10)
        self.factor=nn.Parameter(torch.full((4,21),-.5))
        self.open_weight=nn.Parameter(torch.eye(4)*.25)

    def plan(self,x,signal):
        h=self.feedback(signal)
        query=self.query[None]+self.adjust(h).reshape(len(h),29,64)
        pi=self.prioritize(h).softmax(1)
        prior=(pi[:,:,None]*x['att']).sum(1)
        s=(self.relevance(x['field'])*(self.grid_query+h)[:,None]).sum(2)/8.
        s=s+torch.log(prior.clamp_min(1.e-8))
        return query,s,s.topk(16,1).indices

    def forward(self,x,raw,plan,donor=None,wrong=False,flat=False,no_direct=False,no_factor=False):
        q,s,ids=plan
        # Score and footprint refer to the intended address, even if content is deliberately displaced.
        locations=(ids+72)%144 if wrong else ids
        row=torch.arange(len(q),device=q.device) if donor is None else donor
        v=raw[row[:,None],locations]
        if flat:
            v=v.mean(2,keepdim=True).expand_as(v)
        k,value=self.proj(v.float()).split([64,128],-1)
        # Subtract one reference before centering so constant input stays exactly zero in float32.
        value=value.float()-value[:,:,:1].float()
        value=value-value.mean(2,keepdim=True)
        local=(q@k.flatten(1,2).transpose(1,2)).reshape(len(q),29,16,25).float()/8.
        empty=self.null[None,:,None,None].expand(len(q),29,16,1)
        a=torch.cat((empty,local),3).softmax(3)
        foot=x['att'].gather(2,ids[:,None].expand(-1,29,-1))
        w=(foot.clamp_min(1.e-8).log()+s.gather(1,ids)[:,None]).softmax(2)
        e=(w[:,:,:,None]*a[:,:,:,1:]).flatten(2)@value.flatten(1,2)
        score=(self.out(e).tanh()*self.weight).sum(2)
        r=x['z'][:,4:]
        dr=score[:,4:25]
        direct=pooled(score,self.open_weight)
        factor=((r+dr).sigmoid()-r.sigmoid())@(self.M*F.softplus(self.factor)).T
        du=(0 if no_direct else direct)+(0 if no_factor else factor)
        energy=x['energy']+du@self.states.T
        z=torch.cat((margins(energy,self.states),r+dr),1)
        return dict(z=z,energy=energy,delta=torch.cat((du,dr),1),direct=direct,factor=factor,
                    null=(w*a[:,:,:,0]).sum(2))


def objective(out,y,prior,previous=None):
    z=out['z']
    combo=(y[:,:4].long()*(1<<torch.arange(4,device=y.device))).sum(1)
    act=F.cross_entropy(out['energy'],combo)
    # Inverse sampling log-odds correction: the weighted BCE optimum is logit(p)+log(w).
    pos=((1-prior[4:])/prior[4:]).sqrt().clamp(1.,5.)
    rsn=F.binary_cross_entropy_with_logits(z[:,4:]+pos.log(),y[:,4:],pos_weight=pos)
    weight=((y[:,None]>0)&(y[None,:]==0)).float()
    if previous is not None:
        weight=weight*torch.exp(-(previous[:,None]-previous[None,:]).abs())
    pair=(weight*F.softplus(z[None,:]-z[:,None])).sum((0,1))/weight.sum((0,1)).clamp_min(1.)
    rank=.5*(pair[:4].mean()+pair[4:].mean())
    return act+rsn+(.15 if previous is None else .25)*rank


def nearest(signal,g):
    dist=torch.cdist(signal,signal)
    dist.masked_fill_(g[:,None]==g[None,:],torch.inf)
    need(torch.isfinite(dist.min(1).values).all(),'Missing cross-source control')
    return dist.argmin(1)


def detached(x):
    return {k:v.detach() for k,v in x.items()}


def train_batch(model,optimizer,raw,y,group,scale,first):
    base=model['coarse'](raw.float().mean(2))
    x=detached(base)
    prior=model['coarse'].prior
    donor=nearest(x['z'].sigmoid(),group)
    losses=[objective(base,y,prior)]
    for tag in ('plain','live'):
        arm=model[tag]
        signal=x['feedback']*(scale if tag=='live' else 0.)
        plan=arm.plan(x,signal)
        pred=arm(x,raw,plan)
        neg=arm(x,raw,plan,donor=donor)
        losses.append(objective(pred,y,prior,x['z'])+.30*neg['delta'].square().mean())
        if first:
            need(torch.equal(arm(x,raw,plan,flat=True)['z'],x['z']),'Flat modified output')
            need(all(u is None for u in torch.autograd.grad(losses[-1],list(model['coarse'].parameters()),
                allow_unused=True,retain_graph=True)),'Reader leaked gradients')
    if first:
        need(torch.equal(losses[1],losses[2]),'Unequal initial controls')
    optimizer.zero_grad(set_to_none=True)
    sum(losses).backward()
    norms=[torch.nn.utils.clip_grad_norm_(arm.parameters(),1.,error_if_nonfinite=True) for arm in model.values()]
    if first or scale:
        need(all(float(v)>0 for v in norms),'Disconnected arm')
    if scale and first is False:
        need(model['live'].adjust.weight.grad is not None and model['live'].prioritize.weight.grad is not None,
             'Disconnected feedback')
    optimizer.step()
    return torch.stack(losses).detach(),torch.stack(norms).detach()


@torch.no_grad()
def audit(model,raw,group,complete):
    x=model['coarse'](raw.float().mean(2))
    live=model['live']
    feedback=x['feedback']
    plain=model['plain'].plan(x,feedback*0.)
    plan=live.plan(x,feedback)
    rows={'base':x['z'],'plain':model['plain'](x,raw,plain)['z']}
    y=live(x,raw,plan)
    rows['live']=y['z']
    if complete:
        donor=nearest(x['z'].sigmoid(),group)
        blank=live.plan(x,feedback*0.)
        displaced=live.plan(x,feedback[donor])
        need(torch.equal(live(x,raw,plan,flat=True)['z'],x['z']),'Nonzero flat')
        need(torch.allclose(margins(y['energy'],live.states).sigmoid().double(),y['energy'].double().softmax(1)@live.states.double(),
                            atol=2.e-6,rtol=1.e-5),'Wrong action marginal')
        rows.update(shift=live(x,raw,plan,wrong=True)['z'],donor=live(x,raw,plan,donor=donor)['z'],
            no_feedback=live(x,raw,blank)['z'],wrong_query=live(x,raw,(displaced[0],*plan[1:]))['z'],
            wrong_route=live(x,raw,(plan[0],*displaced[1:]))['z'],
            no_direct=live(x,raw,plan,no_direct=True)['z'],no_factor=live(x,raw,plan,no_factor=True)['z'],
            addr=plan[2],open_addr=plain[2],blank_addr=blank[2],donor_addr=displaced[2],source=group[donor],
            direct=y['direct'],factor=y['factor'],null=y['null'])
    return rows


@torch.no_grad()
def encode(dino,batch):
    x=batch['image'].cuda(non_blocking=True)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        h=dino.backbone.prepare_tokens(x)
        states=[]
        for i,block in enumerate(dino.backbone.blocks,1):
            if i>11:
                break
            h=block(h)
            if i in (3,7,11):
                states.append(dino.backbone.norm(h)[:,1:])
    return reducer(torch.stack(states,1))


@torch.no_grad()
def evaluate(root,tag,model,dino,ds,images,group,order,smoke):
    from fate_oia.engine.ci26_base import log, truth
    from fate_oia.engine.ci27_replay import atomic_npz
    from fate_oia.engine.train_ci26 import check_batch_names

    model.eval()
    names=[ds.samples[i].file_name for i in order]
    rows={}
    pos=0
    for batch in images.order(order):
        n=check_batch_names([batch],names,pos)
        g=torch.as_tensor(group[order[pos:pos+n]],device='cuda')
        raw=encode(dino,batch)
        out=audit(model,raw,g,tag=='outer')
        if pos==0:
            again=audit(model,raw,g,tag=='outer')
            need(all(torch.equal(t,again[k]) for k,t in out.items()),'Nondeterministic predictions')
        out['y']=truth(batch).bool()
        out['group']=g
        for k,v in out.items():
            rows.setdefault(k,[]).append(v.cpu().numpy())
        pos+=n
        if pos%900==0 or pos==len(order):
            log(root,'evaluation',tag=tag,n=pos)
    need(pos==len(order),'Missing images')
    all_rows={k:np.concatenate(v) for k,v in rows.items()}
    need(all(np.isfinite(x).all() for x in all_rows.values()),'Nonfinite evaluation')
    return atomic_npz(root/(tag+'.npz'),names=np.array(names),idx=np.array(order),**all_rows)


def run(root,resume,smoke):
    from fate_oia.engine.ci26_base import (OrderedImages, atomic, digest_state, file_sha256, load,
        log, make_base, object_sha256, seed_all, truth)
    from fate_oia.engine.ci27_data import data, load_plan, split_indices
    from fate_oia.engine.train_ci26 import source_id, shuffled, check_batch_names

    cfg,opt,ds,_=data()
    scan=Path('../ci27_scan01/data.json')
    prev=json.loads(Path('../ci28_static01/manifest.json').read_bytes())
    need(source_id()==prev['source'] and file_sha256(scan)==prev['scan'],'Input changed')
    g,split=load_plan(scan,ds)
    group=np.unique(g,return_inverse=True)[1].reshape(-1)
    fit,cal,outer=split_indices(g,split,4)
    fit=sorted(set(fit)-set(cal))
    outer=shuffled(outer,23275)
    need((len(fit),len(cal),len(outer))==(11646,1312,3124) and len(set(g))==sum(len(set(group[k]))
          for k in [fit,cal,outer]),'Source leak')
    # No use of held-out prevalences. The base never sees calibration labels during optimization.
    labels=np.asarray([ds.samples[j].action+ds.samples[j].reason for j in fit],dtype=np.float32)
    initial=(labels.sum(0)+1)/(len(labels)+2)
    counts=np.bincount((labels[:,:4]@2**np.arange(4)).astype(int),minlength=16)+1
    if smoke:
        fit,cal,outer=fit[:60],cal[:30],outer[:30]
    seed=282113
    epochs=2 if smoke else 4
    batch=30
    steps=math.ceil(len(fit)/batch)
    spec=dict(script=file_sha256(Path(__file__)),source=prev['source'],scan=prev['scan'],test=False,smoke=smoke,
        fit=len(fit),cal=len(cal),held=len(outer),seed=seed,epochs=epochs,batch=batch,steps=steps,
        split=[object_sha256(k) for k in (fit,cal,outer)],feature_cache=False,backbone=opt['public_sha256'],
        selection='last epoch only',lvls=[3,7,11],cells=144,budget=16,patches=25,lr=.00075,wd=.03,
        warm=.08,clip=1.,feedback=[0.,1.] if smoke else [0.,1/3,2/3,1.],views=1,
        priors=initial.tolist(),counts=counts.tolist(),
        protocol='train only. calibration cuts from base, shared across all interventions. source-clustered contrasts')
    key=object_sha256(spec)
    if resume:
        need(json.loads((root/'manifest.json').read_bytes())['identity']==key and not (root/'COMPLETE.json').exists(),'Changed protocol')
    else:
        atomic(root/'manifest.json',dict(identity=key,**spec))
    log(root,'protocol',**spec)
    seed_all(seed)
    dino=make_base(cfg,opt).foundation.dino.eval().requires_grad_(False)
    need(tuple(dino.selected_layers)==(3,7,11) and all(b.attn.ci26_fast for b in dino.backbone.blocks),'Trunk config')
    before=digest_state(dino.state_dict())
    seed_all(seed)
    base=Coarse(torch.tensor(initial),torch.tensor(counts/counts.sum(),dtype=torch.float32))
    reader=Read()
    model=nn.ModuleDict({'coarse':base,'plain':reader,'live':copy.deepcopy(reader)}).cuda()
    need(digest_state(reader.state_dict())==digest_state(model['live'].state_dict()),'Unequal reader init')
    log(root,'init',backbone=before,params={k:sum(p.numel() for p in m.parameters()) for k,m in model.items()},
        reader=digest_state(reader.state_dict()),model=digest_state(model.state_dict()))
    optimizer=torch.optim.AdamW(model.parameters(),lr=spec['lr'],weight_decay=spec['wd'])
    latest=root/'last.pth'
    start=0
    if resume:
        ck=load(latest)
        need(ck['identity']==key and ck['backbone']==before,'Bad checkpoint')
        model.load_state_dict(ck['model'])
        optimizer.load_state_dict(ck['optimizer'])
        start=ck['step']
    images=OrderedImages(ds,cfg,batch,4,seed)
    total=epochs*steps
    for epoch in range(start//steps,epochs):
        scale=spec['feedback'][epoch]
        order=shuffled(fit,seed+epoch+1)
        pos=max(0,(start-epoch*steps)*batch)
        names=[ds.samples[i].file_name for i in order]
        model.train()
        for j,b in enumerate(images.order(order[pos:]),pos//batch):
            t=epoch*steps+j+1
            n=check_batch_names([b],names,pos)
            r=t/total
            c=max(0.,r-spec['warm'])/(1.-spec['warm'])
            lr=spec['lr']*min(1.,r/spec['warm'])*(.55+.45*math.cos(math.pi*c))
            optimizer.param_groups[0]['lr']=lr
            grp=torch.as_tensor(group[order[pos:pos+n]],device='cuda')
            raw=encode(dino,b)
            losses,norms=train_batch(model,optimizer,raw,truth(b).cuda(),grp,scale,t==1)
            if t==1:
                with torch.no_grad():
                    check=audit(model,raw,grp,True)
                    need(torch.equal(check['plain'],check['no_feedback']),'Zero feedback not equal')
                    log(root,'contracts',flat=True,isolated=True,equal=True,exact_marginal=True)
            if j==0 and scale>0:
                grads={k:float(p.grad.norm()) for k,p in model['live'].named_parameters()
                       if k in ('feedback.0.weight','adjust.weight','prioritize.weight','relevance.weight')}
                need(len(grads)==4 and min(grads.values())>0,'Feedback path dead')
                log(root,'feedback',epoch=epoch+1,scale=scale,grads=grads)
            pos+=n
            if j%40==0 or pos==len(fit):
                log(root,'update',epoch=epoch+1,step=t,n=pos,loss=losses.tolist(),grad=norms.tolist(),
                    peak_mib=torch.cuda.max_memory_reserved()//2**20,lr=lr,scale=scale)
            if t%80==0 or t==1 or pos==len(fit):
                atomic(latest,dict(identity=key,step=t,backbone=before,model=model.state_dict(),optimizer=optimizer.state_dict()))
        need(pos==len(fit) and t==(epoch+1)*steps,'Incomplete training pass')
        identical=digest_state(reader.state_dict())==digest_state(model['live'].state_dict())
        need(identical==(epoch==0),'Bad warmup or feedback')
        log(root,'coverage',epoch=epoch+1,n=pos,order=object_sha256(order),identical=identical)
    ck=load(latest)
    final=digest_state(model.state_dict())
    need(digest_state(ck['model'])==final and ck['step']==total and ck['identity']==key,'Checkpoint drift')
    model.load_state_dict(ck['model'])
    files={tag:evaluate(root,tag,model,dino,ds,images,group,index,smoke) for tag,index in [('cal',cal),('outer',outer)]}
    need(digest_state(model.state_dict())==final and digest_state(dino.state_dict())==before,'State drift during evaluation')
    atomic(root/'COMPLETE.json',dict(identity=key,files=files,smoke=smoke,test=False,steps=total,
        checkpoint=file_sha256(latest),weights=final,backbone=before))
    log(root,'complete',n=len(outer),steps=total,weights=final)


if __name__=='__main__':
    import msvcrt
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    args.root.mkdir(exist_ok=args.resume)
    with (args.root/'lock').open('a+b') as fp:
        fp.seek(0)
        msvcrt.locking(fp.fileno(),msvcrt.LK_NBLCK,1)
        run(**vars(args))
