"""Same-image conditional visual verification; new attention only after sparse recruitment."""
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


ARMS=('uniform','uncertain','dispute')
SEED=282113
STEPS=389
DESIGN=dict(warmup=1,epochs=4,coarse=144,fine=192,reason_tokens=21,half=96,
            input_levels=[3,7,10,11],block=11,patch_mask=.20,mask_sample=.5,
            mask_only_in_proposal=True,rank=.2,match=.2,donor=.1,drift=.001,
            head_lr=.00075,block_lr=.00015,wd=.03,decision='last epoch, no test',
            scope='Dynamic allocation of fixed budget after full-frame inference. No token adaptivity claim.')


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def read(p):
    return json.loads(p.read_bytes())


def module(p,name):
    spec=importlib.util.spec_from_file_location(name,p)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def order_tiles(x):
    return x.reshape(len(x),9,5,16,5,384).transpose(2,3).reshape(len(x),144,25,384)


@torch.no_grad()
def encode(ref,dino,batch):
    backbone=dino.backbone
    device=next(backbone.parameters()).device
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=device.type=='cuda'):
        h=backbone.prepare_tokens(batch['image'].to(device,non_blocking=True))
        levels=[]
        for i,block in enumerate(backbone.blocks[:11],1):
            h=block(h)
            if i==10:
                raw10=order_tiles(h[:,1:]).float()
            if i in (3,7,11):
                levels.append(backbone.norm(h)[:,1:])
    return ref.reducer(torch.stack(levels,1)).float(),raw10


def track(net,v,geo,hidden=None):
    w=(net.query@net.key).transpose(0,1)*net.layers.softmax(-1)[:,:,None]
    s=F.linear(v,w.flatten(1)/8.)+F.linear(geo,net.loc)
    temp=2.5 if net.temp is None else F.softplus(net.temp)+.35
    logits=(s/temp).transpose(1,2)
    if hidden is not None:
        logits=logits.masked_fill(hidden[:,None],-torch.inf)
    att=logits.softmax(-1)
    nodes=net.value(att@v)
    return (nodes*net.readout).sum(-1),att,nodes


@torch.no_grad()
def propose(d,head,raw,hidden=None):
    tokens=raw.flatten(1,2)
    a,aa,n=track(head.a,tokens,head.geo,hidden)
    r,ar,_=track(head.r,tokens,head.geo,hidden)
    r=r+head.bias
    vis=a[:,:4]+a[:,4:]@head.residual.T
    support=d.center(r,head.prior[4:].logit())@(head.signs*F.softplus(head.factor)).T
    e=(vis+support)@head.states.T+head.interact(n[:,:4].mean(1))@head.cross.T+head.combos
    z=torch.cat((d.marginal(e,head.states),r),1)
    # The weighted BCE already adds log(w) inside the loss. Use inference logits here.
    pa,pr=z[:,:4].sigmoid(),r.sigmoid()
    pos=(pr[:,None]*(head.signs>0)).amax(2)
    neg=(pr[:,None]*(head.signs<0)).amax(2)
    conflict=pos*(1.-neg)*(1.-pa)+neg*(1.-pos)*pa
    uncertainty=4*pa*(1.-pa)
    ar_role=F.normalize(pr[:,None]*head.signs.abs(),p=1,dim=2)@ar
    heat=(F.normalize(conflict+.05,p=1,dim=1)[:,:,None]*(ar_role+aa[:,:4])*.5).sum(1)
    edge=(F.normalize(uncertainty+.05,p=1,dim=1)[:,:,None]*aa[:,:4]).sum(1)
    weight=pr*((1.-pa)@(head.signs>0).float()+pa@(head.signs<0).float())
    return dict(z=z,energy=e,heat=heat,edge=edge,focus=weight,conflict=conflict)


def regular(device):
    y=((torch.arange(12,device=device)+.5)*45/12).long()[:,None]
    x=torch.arange(16,device=device)[None]*5+2
    return ((y//5*16+x//5)*25+y%5*5+x%5).flatten()


def choose(prop):
    heat,edge=prop['heat'],prop['edge']
    first=heat.topk(96,dim=1).indices
    second=edge.scatter(1,first,-torch.inf).topk(96,dim=1).indices
    return dict(uniform=regular(edge.device).expand(len(edge),-1),
                uncertain=edge.topk(192,dim=1).indices,dispute=torch.cat((first,second),1))


def gather(raw,h,idx,donor=None):
    rows=torch.arange(len(raw),device=raw.device) if donor is None else donor
    return h.mean(2),h.flatten(1,2)[rows[:,None],idx],raw.flatten(1,2)[rows[:,None],idx,:768]


class Verify(nn.Module):
    def __init__(self,block,n):
        super().__init__()
        self.block=copy.deepcopy(block).requires_grad_(True).eval()
        self.skip=nn.Linear(768,384,bias=False)
        nn.init.zeros_(self.skip.weight)
        self.key=nn.Linear(384,64,bias=False)
        self.value=nn.Linear(384,192,bias=False)
        self.q=nn.Parameter(torch.randn(n,64)/8.)
        self.scale=nn.Parameter(torch.zeros(n))
        self.null=nn.Parameter(torch.full((n,),-1.))
        self.out=nn.Parameter(torch.zeros(n,192))

    def forward(self,inputs,norm,extra=None):
        coarse,fine,low=inputs
        v=torch.cat((coarse,fine+self.skip(low)),1)
        if extra is not None:
            v=torch.cat((v,extra),1)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=v.is_cuda):
            verified=norm(self.block(v)[:,144:336]).float()
        sim=F.normalize(self.q,dim=1)@F.normalize(self.key(verified),dim=-1).transpose(1,2)
        sim=sim*(.5+7.5*self.scale.sigmoid())[:,None]
        # Put the null probability AFTER LN so that LN cannot divide it away.
        hit=(sim.logsumexp(-1)-math.log(sim.size(-1))-self.null).sigmoid()
        vec=F.layer_norm(sim.softmax(-1)@self.value(verified),(192,)).tanh()*hit[...,None]
        return (vec*self.out).sum(-1),vec,hit


class Fork(nn.Module):
    def __init__(self,head,block):
        super().__init__()
        self.r=Verify(block,21)
        self.a=Verify(block,8)
        for name,val in (('bias',head.prior[4:].logit()),('sign',head.signs),('states',head.states)):
            self.register_buffer(name,val.detach().clone())
        self.map=nn.Linear(194,384,bias=False)
        self.identity=nn.Parameter(torch.randn(21,384)*.02)
        self.direct=nn.Parameter(torch.eye(4)*.25)
        self.gate=nn.Linear(192,1)
        self.inc=nn.Parameter(torch.full((4,21),-1.5))
        self.old=nn.Parameter(torch.full((4,21),-1.5))
        self.gamma=nn.Parameter(torch.zeros(()))

    def forward(self,d,prop,inputs,norm,link=True,tokens=True,private=True):
        if inputs is None:
            return dict(z=prop['z'],energy=prop['energy'])
        dr,vec,hr=self.r(inputs,norm)
        start=prop['z'][:,4:]
        z=start+dr
        new=d.center(z,self.bias)
        diff=new-d.center(start,self.bias)
        token=torch.cat((vec.detach(),new[:,:,None],diff[:,:,None]),2)
        # The no-token intervention holds the length and reason identities fixed.
        extra=self.map(token if tokens else torch.zeros_like(token))+self.identity
        a,h,ha=self.a(inputs,norm,extra)
        gate=ha[:,:4]*self.gate(h[:,:4]).squeeze(-1).sigmoid()
        vis=a[:,:4]+a[:,4:]@self.direct.T
        bridge=gate*(diff@(self.sign*F.softplus(self.inc)).T+
                     self.gamma.tanh()*(new@(self.sign*F.softplus(self.old)).T))
        u=vis*float(private)+bridge*float(link)
        e=prop['energy']+u@self.states.T
        pred=torch.cat((d.marginal(e,self.states),z),1)
        return dict(z=pred,energy=e,vis=vis,bridge=bridge,hit=torch.cat((ha,hr),1),gate=gate)


def mixed(d,prop,o,head,y,group):
    role=(y[:,4:]@(head.signs>0).float().T>0).int()-(y[:,4:]@(head.signs<0).float().T>0).int()
    mask=(role[:,None]==role[None])&(group[:,None]!=group[None])[:,:,None]
    mask=mask&(y[:,None,:4]>0)&(y[None,:,:4]==0)
    z=d.marginal(prop['energy']+o['vis']@head.states.T,head.states)
    n=mask.sum((0,1))
    return ((mask*F.softplus(z[None]-z[:,None])).sum((0,1))/n.clamp_min(1)).mean(),n


def objective(d,ex,net,head,prop,real,false,y,group,block):
    z,prior=real['z'],prop['z']
    bad=false['z']-prior
    reject=F.relu(bad.abs()-.15*(z-prior).detach().abs()).square()+.04*bad.square()
    weighted=d.losses(real,y,head.prior)[1][:,4:]
    w=1.+2.*prop['focus']
    base_r=(weighted*w).sum()/w.sum()
    k=(y[:,:4].long()*(1<<torch.arange(4,device=y.device))).sum(1)
    base_a=F.cross_entropy(real['energy'],k)
    same,n=mixed(d,prop,real,head,y,group)
    def drift(t):
        return sum((p-q).square().sum() for p,q in zip(t.block.parameters(),block.parameters()))
    # Both ranking terms use the same positive pair convention as the first stage.
    rank_a=ex.ranking(torch.cat((z[:,:4],prior[:,4:]),1),y,focus=prior)
    rank_r=ex.ranking(torch.cat((prior[:,:4],z[:,4:]),1),y,focus=prior)
    # Remove the inactive head's constant; retain a coefficient of .2 per task.
    ref=ex.ranking(prior,y,focus=prior)
    loss_a=base_a+.4*(rank_a-ref)+.2*same+.1*reject[:,:4].mean()+.001*drift(net.a)
    loss_r=base_r+.4*(rank_r-ref)+.1*reject[:,4:].mean()+.001*drift(net.r)
    return loss_a,loss_r,n


def buckets(net):
    blocks=[*net.a.block.parameters(),*net.r.block.parameters()]
    exclude={id(v) for v in blocks}
    return [p for p in net.parameters() if id(p) not in exclude],blocks


def hidden_slots(n,device,t):
    rng=torch.Generator(device=device).manual_seed(SEED+815000+t)
    mask=torch.rand(n,3600,device=device,generator=rng)<.2
    return mask&(torch.rand(n,1,device=device,generator=rng)<.5)


def check_links(head,net,a,r,zero,task):
    a_vars=[p for k,p in net.named_parameters() if not k.startswith('r.')]
    r_vars=list(net.r.parameters())
    first=list(head.parameters())
    for loss,stop in [(a,r_vars+first),(r,a_vars+first)]:
        bad=torch.autograd.grad(loss,stop,retain_graph=True,allow_unused=True)
        check(all(v is None or not v.any() for v in bad),'Cross-task contamination')
    signals=[]
    # A drift penalty can make a disconnected layer appear to have a gradient.
    for loss,fork in zip(task,(net.a,net.r)):
        grads=torch.autograd.grad(loss,(fork.out,fork.block.attn.qkv.weight),retain_graph=True)
        vals=[v.norm() for v in grads]
        check(vals[0]>0 and ((vals[1]==0) if zero else vals[1]>0),'Inactive visual gradient')
        signals.append([float(x) for x in vals])
    return signals


def build(d,ex,ref,exchange,spec,backbone):
    counts=np.asarray(spec['counts'])
    freq=torch.tensor(counts/counts.sum(),dtype=torch.float32)
    head=d.build(ex,exchange,torch.tensor(spec['priors']),freq,ref.polarities())['open']['field']
    device=next(backbone.parameters()).device
    template=Fork(head,backbone.blocks[10])
    nets=nn.ModuleDict({k:copy.deepcopy(template) for k in ARMS}).to(device)
    head=head.to(device)
    local,blocks=[sum([buckets(net)[i] for net in nets.values()],[]) for i in (0,1)]
    all_params=[*head.parameters(),*local,*blocks]
    check(len(set(map(id,all_params)))==len(all_params)==len(list(head.parameters()))+len(list(nets.parameters())),
          'Parameter sharing or omissions')
    optim=torch.optim.AdamW([dict(params=head.parameters()),dict(params=local),dict(params=blocks)],weight_decay=.03)
    return head,nets,optim


def schedule(t):
    def lr(x):
        return min(1.,x/.08)*(.55+.45*math.cos(math.pi*max(0.,x-.08)/.92))
    second=lr(max(0.,(t-STEPS)/(3*STEPS)))
    return DESIGN['head_lr']*lr(t/(4*STEPS)),DESIGN['head_lr']*second,DESIGN['block_lr']*second


def donors(prop,group):
    z=prop['z'].sigmoid()
    dist=torch.cdist(z,z).masked_fill(group[:,None]==group[None,:],torch.inf)
    result=dist.argmin(1)
    check((group[result]!=group).all(),'No cross-source donor')
    return result


def clip(net):
    reason=list(net.r.parameters())+[net.bias] if isinstance(net.bias,nn.Parameter) else list(net.r.parameters())
    skip=set(map(id,reason))
    action=[p for p in net.parameters() if id(p) not in skip]
    return torch.stack([nn.utils.clip_grad_norm_(p,1.,error_if_nonfinite=True) for p in (action,reason)])


def step(head,nets,opt,dino,ref,ex,d,batch,y,group,t,audit):
    for pg,lr in zip(opt.param_groups,schedule(t)):
        pg['lr']=lr
    opt.zero_grad(set_to_none=True)
    backbone=dino.backbone
    raw,h=encode(ref,dino,batch)
    if audit and y.is_cuda:
        check(torch.equal(raw,ref.encode(dino,batch).float()),'RGB encoder mismatch')
    pred=head(raw)
    main=d.losses(pred,y,head.prior)[0].mean()+.20*ex.ranking(pred['z'],y)
    main.backward()
    diagnostics={'base':torch.cat([main.detach().view(1),clip(head)])}
    paths={}
    if t>STEPS:
        prop=propose(d,head,raw)
        if audit:
            check(torch.equal(pred['z'],prop['z']),'Full proposal drift')
            before=[p.grad.clone() for p in head.parameters()]
        masked=propose(d,head,raw,hidden_slots(len(raw),raw.device,t))
        addresses=choose(masked)
        donor=donors(prop,group)
        for name,net in nets.items():
            ids=addresses[name]
            clean=net(d,prop,gather(raw,h,ids),backbone.norm)
            wrong=net(d,prop,gather(raw,h,ids,donor),backbone.norm)
            if t==STEPS+1:
                check(torch.equal(clean['z'],prop['z']) and torch.equal(wrong['z'],prop['z']),'Nonzero start')
            a,r,n=objective(d,ex,net,head,prop,clean,wrong,y,group,backbone.blocks[10])
            if audit:
                k=(y[:,:4].long()*(1<<torch.arange(4,device=y.device))).sum(1)
                task=(F.cross_entropy(clean['energy'],k),d.losses(clean,y,head.prior)[1][:,4:].mean())
                paths[name]=check_links(head,net,a,r,t==STEPS+1,task)
                del task
            (a+r).backward()
            terms=[a.detach(),r.detach(),*(clean['z']-prop['z']).detach().abs().split([4,21],1)]
            diagnostics[name]=torch.cat([torch.stack([v.mean() for v in terms]),clip(net),n.float()])
            del clean,wrong,a,r
        if audit:
            check(all(torch.equal(g,p.grad) for g,p in zip(before,head.parameters())),'Second stage updated first stage')
    if audit:
        check(not any(p.grad is not None for p in backbone.parameters()),'Unfrozen public DINO')
    opt.step()
    return diagnostics,paths


@torch.no_grad()
def views(d,head,nets,raw,h,norm,group,detail):
    prop=propose(d,head,raw)
    check(torch.equal(prop['z'],head(raw)['z']),'Base replay')
    addresses=choose(prop)
    out=dict(base=prop['z'])
    for arm,net in nets.items():
        idx=addresses[arm]
        feed=gather(raw,h,idx)
        clean=net(d,prop,feed,norm)
        out[arm]=clean['z']
        check(torch.equal(net(d,prop,None,norm)['z'],out['base']),'Empty read differs')
        if not detail or arm!='dispute':
            continue
        donor=donors(prop,group)
        low=(prop['heat']+prop['edge']).scatter(1,idx,torch.inf).topk(192,1,largest=False).indices
        for tag,k in [('uniform',addresses['uniform']),('uncertain',addresses['uncertain']),('low',low)]:
            out['at_'+tag]=net(d,prop,gather(raw,h,k),norm)['z']
        out['donor']=net(d,prop,gather(raw,h,idx,donor),norm)['z']
        out['donor_group']=group[donor]
        for tag,options in [('no_link',dict(link=False)),('no_tokens',dict(tokens=False)),
                            ('no_both',dict(link=False,tokens=False)),('no_private',dict(private=False))]:
            trial=net(d,prop,feed,norm,**options)
            check(torch.equal(trial['z'][:,4:],clean['z'][:,4:]),'Intervention changed reason prediction')
            out[tag]=trial['z'][:,:4]
        out['conflict']=prop['conflict']
        out['chosen']=idx.short()
        out['uncertain_idx']=addresses['uncertain'].short()
        out['low_idx']=low.short()
        out['hit']=clean['hit'].mean(1)
        for item in ('gate','bridge','vis'):
            out[item]=clean[item]
    return out


@torch.no_grad()
def evaluate(root,tag,head,nets,dino,ref,d,loader,ds,idx,groups,parent):
    from fate_oia.engine.ci26_base import truth,log
    from fate_oia.engine.ci27_replay import atomic_npz
    from fate_oia.engine.train_ci26 import check_batch_names
    names=[ds.samples[i].file_name for i in idx]
    head.eval()
    nets.eval()
    rows={}
    pos=0
    for batch in loader.order(idx):
        n=check_batch_names([batch],names,pos)
        raw,h=encode(ref,dino,batch)
        group=torch.as_tensor(groups[idx[pos:pos+n]],device=raw.device)
        out=views(d,head,nets,raw,h,dino.backbone.norm,group,tag=='outer')
        out['y']=truth(batch).bool()
        for k,v in out.items():
            rows.setdefault(k,[]).append(v.cpu().numpy())
        pos+=n
        if pos%900==0 or pos==len(idx):
            log(root,'eval',tag=tag,n=pos)
    arr={k:np.concatenate(v) for k,v in rows.items()}
    check(pos==len(idx) and all(np.isfinite(x).all() for x in arr.values()),'Invalid evaluation')
    if tag!='seen':
        with np.load(parent/(tag+'.npz'),allow_pickle=False) as old:
            check(np.array_equal(old['names'],names) and np.array_equal(old['y'],arr['y']),'Archive membership')
            log(root,'baseline_replay',tag=tag,n=pos,exact=np.array_equal(arr['base'],old['open_g']),
                max_error=float(np.max(np.abs(arr['base']-old['open_g']))))
    return atomic_npz(root/(tag+'.npz'),names=np.array(names),idx=np.array(idx),group=groups[idx],**arr)


def trainer(root,source,exchange,addon,resume):
    from fate_oia.engine.ci26_base import OrderedImages,atomic,digest_state,file_sha256,load,log,make_base,object_sha256,seed_all,truth
    from fate_oia.engine.ci27_data import data,load_plan,split_indices
    from fate_oia.engine.train_ci26 import source_id,shuffled,check_batch_names,verify_space
    parent=Path('../ci28_demand02')
    m,end=[read(parent/k) for k in ('manifest.json','COMPLETE.json')]
    spec=read(Path('../ci28_exchange01/manifest.json'))
    scan=Path('../ci27_scan01/data.json')
    check(m['identity']==end['identity'] and spec['identity']==m['parent'] and not end['test'] and
          m['seed']==SEED and m['source']==source_id() and m['scan']==file_sha256(scan) and
          m['ref']==file_sha256(source) and m['exchange']==file_sha256(exchange) and m['addon']==file_sha256(addon)
          and all(file_sha256(parent/(k+'.npz'))==v for k,v in end['files'].items()),'Parent or source mismatch')
    ex,d=module(exchange,'exchange'),module(addon,'demand')
    ref=ex.load_source(source)
    cfg,opt,ds,_=data()
    g,split=load_plan(scan,ds)
    groups=np.unique(g,return_inverse=True)[1].reshape(-1)
    fit,cal,outer=split_indices(g,split,4)
    fit=sorted(set(fit)-set(cal))
    outer=shuffled(outer,23275)
    check([len(fit),len(cal),len(outer)]==[11646,1312,3124] and
          [object_sha256(x) for x in (fit,cal,outer)]==m['split'],'Membership or order mismatch')
    seed_all(SEED)
    dino=make_base(cfg,opt).foundation.dino.eval().requires_grad_(False)
    check(digest_state(dino.state_dict())==end['backbone'] and
          all(b.attn.ci26_fast for b in dino.backbone.blocks[:11]),'Public DINO')
    seed_all(SEED)
    head,nets,optim=build(d,ex,ref,exchange,spec,dino.backbone)
    init=[digest_state(net.state_dict()) for net in nets.values()]
    block=digest_state(dino.backbone.blocks[10].state_dict())
    check(len(set(init))==1 and all(digest_state(v.block.state_dict())==block for net in nets.values()
          for v in (net.a,net.r)),'Unequal initial visual blocks')
    info=dict(script=file_sha256(Path(__file__)),source=m['source'],ref=m['ref'],exchange=m['exchange'],
        addon=m['addon'],parent=m['identity'],scan=m['scan'],split=m['split'],backbone=end['backbone'],
        test=False,feature_cache=False,batch=30,seed=SEED,steps=STEPS,epochs=4,fit=len(fit),cal=len(cal),
        outer=len(outer),arms=list(ARMS),initial=init,head_start=digest_state(head.state_dict()),block=block,
        head_params=sum(p.numel() for p in head.parameters()),branch_params=sum(p.numel() for p in nets['dispute'].parameters()),
        design=DESIGN,selection='fourth epoch only; no test')
    key=object_sha256(info)
    manifest=dict(identity=key,**info)
    ckfile=root/'last.pth'
    verify_space(root,opt)
    start=0
    if resume:
        check(read(root/'manifest.json')==manifest and not (root/'COMPLETE.json').exists(),'Resume protocol')
        if ckfile.exists():
            ck=load(ckfile)
            check(ck['identity']==key and 0<ck['step']<=4*STEPS,'Resume identity')
            head.load_state_dict(ck['head'])
            nets.load_state_dict(ck['nets'])
            optim.load_state_dict(ck['optimizer'])
            start=ck['step']
            del ck
            log(root,'resume',step=start)
    else:
        atomic(root/'manifest.json',manifest)
        log(root,'init',identity=key,params=[info['head_params'],info['branch_params']],initial=init)
    loader=OrderedImages(ds,cfg,30,4,SEED)
    reference=[json.loads(r) for r in (parent/'events.jsonl').read_bytes().splitlines() if b'"event":"coverage"' in r]
    for ep in range(start//STEPS,4):
        order=shuffled(fit,SEED+ep+1)
        names=[ds.samples[i].file_name for i in order]
        pos=max(0,(start-ep*STEPS)*30)
        head.train()
        # The copied blocks are trainable but stochastic depth stays disabled for paired comparisons.
        nets.eval()
        for j,batch in enumerate(loader.order(order[pos:]),pos//30):
            t=ep*STEPS+j+1
            n=check_batch_names([batch],names,pos)
            group=torch.as_tensor(groups[order[pos:pos+n]],device='cuda')
            audit=j==0 or t==STEPS+2
            diag,paths=step(head,nets,optim,dino,ref,ex,d,batch,truth(batch).cuda(),group,t,audit)
            pos+=n
            if audit:
                log(root,'gradient',step=t,epoch=ep+1,paths=paths)
            if j%60==0 or pos==len(fit):
                log(root,'update',epoch=ep+1,n=pos,step=t,lr=schedule(t),diag={k:v.tolist() for k,v in diag.items()},
                    peak_mib=torch.cuda.max_memory_reserved()//2**20)
            if pos==len(fit):
                wh=digest_state(head.state_dict())
                wt={k:digest_state(net.state_dict()) for k,net in nets.items()}
                wb=[digest_state(v.block.state_dict()) for net in nets.values() for v in (net.a,net.r)]
                check(object_sha256(order)==reference[ep]['order'] and
                      (list(wt.values())==init if ep==0 else len(set(wt.values()))==3) and
                      (wb==[block]*6 if ep==0 else len(set(wb))==6 and block not in wb),'Pairing or update failure')
                log(root,'coverage',epoch=ep+1,n=pos,step=t,order=object_sha256(order),head=wh,branches=wt,blocks=wb,
                    old_head_equal=wh==reference[ep]['fields'][0])
            if t in (1,STEPS+1) or j%100==99 or pos==len(fit):
                verify_space(root,opt)
                atomic(ckfile,dict(identity=key,step=t,head=head.state_dict(),nets=nets.state_dict(),optimizer=optim.state_dict()))
        check(pos==len(fit),'Image coverage')
    weights=digest_state([head.state_dict(),nets.state_dict()])
    ck=load(ckfile)
    check(ck['identity']==key and ck['step']==4*STEPS and digest_state([ck['head'],ck['nets']])==weights,'Checkpoint mismatch')
    head.load_state_dict(ck['head'])
    nets.load_state_dict(ck['nets'])
    del ck
    seen=shuffled(fit,SEED+101)[:len(cal)]
    files={tag:evaluate(root,tag,head,nets,dino,ref,d,loader,ds,idx,groups,parent)
           for tag,idx in [('cal',cal),('seen',seen),('outer',outer)]}
    check(digest_state([head.state_dict(),nets.state_dict()])==weights and digest_state(dino.state_dict())==end['backbone'],
          'Evaluation mutated model')
    atomic(root/'COMPLETE.json',dict(identity=key,files=files,steps=4*STEPS,n=len(outer),test=False,weights=weights,
           backbone=end['backbone'],checkpoint=file_sha256(ckfile)))
    log(root,'complete',steps=4*STEPS,n=len(outer),weights=weights)


if __name__=='__main__':
    import msvcrt
    parser=argparse.ArgumentParser()
    for arg in ('root','source','exchange','addon'):
        parser.add_argument('--'+arg,type=Path,required=True)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    args.root.mkdir(exist_ok=args.resume)
    with (args.root/'lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            trainer(**vars(args))
        except Exception as exc:
            from fate_oia.engine.ci26_base import log
            log(args.root,'failed',error=type(exc).__name__,message=str(exc)[:550])
            raise
