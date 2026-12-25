"""Matched two-encoding screen: interaction before vs after pooling, no official test."""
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


SEED, STEPS, H = 282113, 389, 96
ARMS = ('wide','late','additive','mabi','swap')
DESIGN = dict(levels=[3,7,11],width=H,rank=32,epochs=4,warmup=1,ramp=1,swap_rate=.25,
              swap_tiles=18,visual_encodings=2,reason='original only, no action gradients',
              controls='wide test-time logit average, late interaction, separable additive before pooling',
              gate_reference='1312 fit images, not calibration or outer',selection='fixed epoch 4')


def check(ok,why):
    if not ok:
        raise ValueError(why)


def module(path,tag):
    s=importlib.util.spec_from_file_location(tag,path)
    m=importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def register(x):
    # Storage is [cell row, cell column, within-cell row, within-cell column].
    return x.reshape(len(x),9,16,5,5,-1).flip((2,4)).reshape_as(x)


def donors(group):
    n=len(group)
    ix=torch.arange(n,device=group.device)
    options=(ix[:,None]+ix[None,:]+1)%n
    ok=group[options]!=group[:,None]
    check(ok.any(1).all(),'No disjoint donor in batch')
    return options[ix,ok.long().argmax(1)]


def contaminate(x,group,t):
    gen=torch.Generator(device=x.device).manual_seed(SEED+910000+t)
    rand=torch.rand((len(x),3),device=x.device,generator=gen)
    sel=rand[:,0]<.25
    row,col=(rand[:,1]*7).long(),(rand[:,2]*11).long()
    offsets=torch.arange(18,device=x.device)
    ids=(row[:,None]+offsets//6)*16+col[:,None]+offsets%6
    a=torch.where(sel)[0]
    b=donors(group)[a]
    ans=x.clone()
    ans[a[:,None],ids[a]]=x[b[:,None],ids[a]]
    return ans,sel.sum()


def param(in_dim,out_dim):
    return nn.Parameter(torch.randn(3,in_dim,out_dim)/math.sqrt(in_dim))


def linear(x,w):
    # [layer, batch*positions, D] for both token and pooled comparisons.
    return torch.bmm(x,w)


class Mixer(nn.Module):
    def __init__(self,base):
        super().__init__()
        self.project=param(384,H)
        self.align=nn.Parameter(torch.eye(H).repeat(3,1,1))
        self.gate1=param(2*H+2,24)
        self.gate2=param(24,1)
        self.sym1=param(2*H,32)
        self.sym2=param(32,H)
        self.odd1=param(2*H,32)
        self.odd2=param(32,H)
        self.gain=nn.Parameter(torch.zeros(3,1,1))
        self.query=nn.Parameter(torch.randn(8,3*H)/math.sqrt(3*H))
        self.geo=copy.deepcopy(base.a.loc)
        self.value=nn.Sequential(nn.LayerNorm(3*H),nn.Linear(3*H,192),nn.GELU(),nn.LayerNorm(192))
        for name in ('residual','factor','interact','combos'):
            setattr(self,name,copy.deepcopy(getattr(base,name)))
        self.readout=copy.deepcopy(base.a.readout)

    def embed(self,x):
        u=x.reshape(-1,3,384).transpose(0,1)
        return linear(F.layer_norm(u,(384,)),self.project)

    def mix(self,a,b,ramp,change='',static=None):
        if change=='off':
            return a,None
        v=b if change=='identity' else linear(b,self.align)
        s=(a+v)*.5
        d=a-v
        c=F.layer_norm(a*v,(H,)) if change!='no_product' else s
        # The entire mirror-dependent increment, including signed differences, is gated.
        if static is None:
            sim=F.cosine_similarity(a,v,dim=-1,eps=1.e-5)[...,None]
            rms=(d.square().mean(-1,keepdim=True)+1.e-6).sqrt()
            joint=torch.cat([c,d,sim,rms],-1)
            gate=linear(F.gelu(linear(joint,self.gate1)),self.gate2).sigmoid()
        else:
            gate=static.expand(3,a.shape[1]//3600,3600,1).reshape(3,-1,1).to(a.dtype)
        sym=linear(F.gelu(linear(torch.cat([c,s],-1),self.sym1)),self.sym2)
        odd=linear(F.gelu(linear(torch.cat([a,d],-1),self.odd1)),self.odd2)
        return a+(ramp*self.gain.tanh()).to(a.dtype)*gate*(sym+odd),gate

    def pool(self,x,geo):
        p=x.transpose(0,1).reshape(-1,3600,3*H)
        w=((F.linear(p,self.query)+F.linear(geo,self.geo))/2.5).transpose(1,2).softmax(-1)
        return w@p,w

    def forward(self,d,head,x,y,reason,key,ramp=1.,change='',static=None):
        check(key in ARMS,'Unknown treatment')
        check(x.shape==y.shape and x.shape[1:]==(144,25,1152),'RGB feature geometry')
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=x.is_cuda):
            a=self.embed(x.detach())
            if key=='wide' or not ramp:
                u,gate=self.mix(a,a,ramp)
                pooled,w=self.pool(u,head.geo)
            elif key=='late':
                b=self.embed(y.detach())
                ax,w=self.pool(a,head.geo)
                by,_=self.pool(b,head.geo)
                u,gate=self.mix(ax.reshape(-1,3,H).transpose(0,1),by.reshape(-1,3,H).transpose(0,1),ramp)
                pooled=u.transpose(0,1).reshape(len(x),8,3*H)
            elif key=='additive':
                b=self.embed(y.detach())
                left,gate=self.mix(a,a,ramp)
                right,_=self.mix(b,b,ramp)
                pooled,w=self.pool((1.-.25*ramp)*left+(.25*ramp)*right,head.geo)
            else:
                b=self.embed(y.detach())
                u,gate=self.mix(a,b,ramp,change,static)
                pooled,w=self.pool(u,head.geo)
        n=self.value(pooled.float())
        z=(n*self.readout).sum(-1)
        v=z[:,:4]+z[:,4:]@self.residual.T
        r=reason.detach()
        support=d.center(r,head.prior[4:].logit())@(head.signs*F.softplus(self.factor)).T
        e=(v+support)@head.states.T+self.interact(n[:,:4].mean(1))@head.cross.T+self.combos
        return dict(z=torch.cat([d.marginal(e,head.states),r],-1),energy=e,gate=gate,att=w)


def build(d,ex,ref,exchange,spec,device):
    counts=np.asarray(spec['counts'])
    freq=torch.tensor(counts/counts.sum(),dtype=torch.float32)
    head=d.build(ex,exchange,torch.tensor(spec['priors']),freq,ref.polarities())['open']['field']
    net=Mixer(head)
    nets=nn.ModuleDict({key:copy.deepcopy(net) for key in ARMS}).to(device)
    head=head.to(device)
    opt=torch.optim.AdamW([dict(params=head.parameters()),dict(params=nets.parameters())],weight_decay=.03)
    return head,nets,opt


def step(f,d,ex,head,nets,opt,x,aligned,group,y,t,audit):
    ramp=min(1.,max(0.,(t-STEPS)/STEPS))
    lr=f.schedule(t)[0]
    for pg in opt.param_groups:
        pg['lr']=lr
    opt.zero_grad(set_to_none=True)
    def loss(v):
        return d.losses(v,y,head.prior)[0].mean()+.20*ex.ranking(v['z'],y)
    pred=head(x)
    main=loss(pred)
    main.backward()
    diag={'base':torch.cat([main.detach().view(1),f.clip(head)])}
    paths={}
    if audit:
        saved=[p.grad.clone() for p in head.parameters()]
    r=pred['z'][:,4:].detach()
    count=torch.zeros((),device=x.device,dtype=torch.long)
    for key,net in nets.items():
        v=aligned
        if key=='swap' and ramp:
            v,count=contaminate(v,group,t)
        q=net(d,head,x,v,r,key,ramp)
        if audit and not ramp:
            if key=='wide':
                reference=q['z'].detach()
            check(torch.equal(reference,q['z']),'Warmup drift')
        obj=loss(q)
        obj.backward()
        if audit:
            parts=[net.project,net.gain,net.gate1,net.align,net.sym2,net.odd2,net.query]
            paths[key]=[float(tensor.grad.norm()) if tensor.grad is not None else 0. for tensor in parts]
            if t>STEPS+1:
                check(min(paths[key])>0,'Dormant fusion gradient '+key)
        clip=nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        diag[key]=torch.stack([obj.detach(),clip,net.gain.detach().abs().mean(),q['gate'].detach().float().mean()])
        del q,obj
    if audit:
        check(all(torch.equal(a,p.grad) for a,p in zip(saved,head.parameters())),'Head contamination')
    opt.step()
    return diag,paths,[lr,ramp],count


@torch.no_grad()
def observe(d,head,nets,x,mirror,group,tag,static):
    y=register(mirror)
    ref,ref2=head(x)['z'],head(mirror)['z']
    remap=[0,1,3,2]
    out=dict(base=ref,mirror=ref2[:,:4],tta=.75*ref[:,:4]+.25*ref2[:,remap])
    r=ref[:,4:]
    if tag=='outer':
        idx=donors(group)
        out.update(donor=idx,foreign=group[idx])
    for key,net in nets.items():
        q=net(d,head,x,y,r,key)
        check(torch.equal(q['z'][:,4:],r),'Reason contamination')
        out[key]=q['z'][:,:4]
        if key=='wide':
            other=net(d,head,mirror,mirror,ref2[:,4:],key)
            out['wide_original']=out[key]
            out['wide_flip']=other['z'][:,:4]
            out[key]=.75*out['wide_original']+.25*out['wide_flip'][:,remap]
        if key not in ('mabi','swap'):
            continue
        gate=q['gate'].reshape(3,len(x),3600,1).float()
        if tag=='seen':
            static[key]+=gate.double().sum(1,keepdim=True)
        elif tag=='outer':
            out[key+'_gate']=gate.mean((2,3)).T
            out[key+'_gate_shift']=(gate-static[key]).abs().mean((2,3)).T
            out[key+'_gain']=net.gain.flatten().expand(len(x),-1)
            for name,v,change,stat in [('off',y,'off',None),('static',y,'',static[key]),('identity',y,'identity',None),
                    ('no_product',y,'no_product',None),('donor',y[idx],'',None),('misaligned',mirror,'',None)]:
                z=net(d,head,x,v,r,key,change=change,static=stat)
                out[key+'_'+name]=z['z'][:,:4]
                out[key+'_'+name+'_tv']=(q['att'].float()-z['att'].float()).abs().sum(-1)*.5
            zero=net(d,head,x,y[idx],r,key,static=torch.zeros_like(static[key]))
            check(torch.equal(out[key+'_off'],zero['z'][:,:4]),'Mirror leak through zero gate')
    return out


@torch.no_grad()
def evaluate(root,tag,d,ref,head,nets,dino,loader,ds,ids,groups,parent,static):
    from fate_oia.engine.ci26_base import log,truth
    from fate_oia.engine.train_ci26 import check_batch_names
    from fate_oia.engine.ci27_replay import atomic_npz
    rows={}
    head.eval()
    nets.eval()
    names=[ds.samples[i].file_name for i in ids]
    pos=0
    for b in loader.order(ids):
        n=check_batch_names([b],names,pos)
        raw=ref.encode(dino,b).float()
        mir=ref.encode(dino,{'image':b['image'].flip(-1)}).float()
        group=torch.as_tensor(groups[ids[pos:pos+n]],device=raw.device)
        out=observe(d,head,nets,raw,mir,group,tag,static)
        out['y']=truth(b).bool()
        for k,v in out.items():
            rows.setdefault(k,[]).append(v.cpu().numpy())
        pos+=n
        if pos%900==0 or pos==len(ids):
            log(root,'eval',tag=tag,n=pos)
    arr={k:np.concatenate(v) for k,v in rows.items()}
    if tag=='seen':
        for k in static:
            static[k]/=pos
            arr[k+'_template']=static[k].squeeze(1).cpu().numpy()
    with np.load(parent/(tag+'.npz'),allow_pickle=False) as old:
        check(pos==len(ids) and np.array_equal(old['names'],names) and np.array_equal(old['idx'],ids) and
              all(np.array_equal(old[k],arr[k]) for k in ('base','y')) and
              all(np.isfinite(v).all() for v in arr.values()),'Historical prediction or row drift')
    log(root,'paired',tag=tag,n=pos,exact=True,views=2,zero_gate=tag=='outer')
    return atomic_npz(root/(tag+'.npz'),idx=np.array(ids),names=np.array(names),group=groups[ids],**arr)


def trainer(root,source,exchange,addon,fork,resume):
    from fate_oia.engine.ci26_base import (OrderedImages,atomic,digest_state,file_sha256,load,log,
                                         make_base,object_sha256,seed_all,truth)
    from fate_oia.engine.ci27_data import data,load_plan,split_indices
    from fate_oia.engine.train_ci26 import source_id,shuffled,check_batch_names,verify_space
    def read(path):
        return json.loads(path.read_bytes())
    parent=Path('../ci28_fork01')
    m,end=[read(parent/k) for k in ('manifest.json','COMPLETE.json')]
    spec=read(Path('../ci28_exchange01/manifest.json'))
    scan=Path('../ci27_scan01/data.json')
    check(m['identity']==end['identity'] and not m['test'] and not end['test'] and end['steps']==4*STEPS and
          m['script']==file_sha256(fork) and m['source']==source_id() and m['scan']==file_sha256(scan) and
          m['ref']==file_sha256(source) and m['exchange']==file_sha256(exchange) and m['addon']==file_sha256(addon)
          and all(file_sha256(parent/(k+'.npz'))==v for k,v in end['files'].items()),'Unpaired control')
    f,d,ex=[module(p,name) for p,name in ((fork,'fork'),(addon,'demand'),(exchange,'exchange'))]
    ref=ex.load_source(source)
    cfg,opt,ds,_=data()
    g,split=load_plan(scan,ds)
    groups=np.unique(g,return_inverse=True)[1].reshape(-1)
    fit,cal,outer=split_indices(g,split,4)
    fit=sorted(set(fit)-set(cal))
    outer=shuffled(outer,23275)
    check([len(fit),len(cal),len(outer)]==[11646,1312,3124] and
          [object_sha256(x) for x in (fit,cal,outer)]==m['split'],'Membership')
    seed_all(SEED)
    dino=make_base(cfg,opt).foundation.dino.eval().requires_grad_(False)
    seed_all(SEED)
    head,nets,optim=build(d,ex,ref,exchange,spec,'cuda')
    def hashes():
        return {k:digest_state(v.state_dict()) for k,v in nets.items()}
    initial=hashes()
    check(digest_state(dino.state_dict())==m['backbone']==end['backbone'] and
          digest_state(head.state_dict())==m['head_start'] and len(set(initial.values()))==1,'Initialization')
    info=dict(script=file_sha256(Path(__file__)),source=m['source'],scan=m['scan'],parent=m['identity'],fork=m['script'],
              ref=m['ref'],exchange=m['exchange'],addon=m['addon'],initial=initial,head_start=m['head_start'],
              split=m['split'],backbone=m['backbone'],test=False,feature_cache=False,fit=len(fit),cal=len(cal),
              outer=len(outer),batch=30,seed=SEED,steps=STEPS,arms=list(ARMS),design=DESIGN,
              params={k:sum(p.numel() for p in v.parameters()) for k,v in nets.items()})
    manifest=dict(identity=object_sha256(info),**info)
    path=root/'last.pth'
    verify_space(root,opt)
    start=0
    swap_count=0
    if resume:
        check(read(root/'manifest.json')==manifest and not (root/'COMPLETE.json').exists(),'Resume protocol')
        if path.exists():
            ck=load(path)
            check(ck['identity']==manifest['identity'] and 0<ck['step']<=4*STEPS,'Bad checkpoint')
            head.load_state_dict(ck['head'])
            nets.load_state_dict(ck['nets'])
            optim.load_state_dict(ck['optimizer'])
            start,swap_count=ck['step'],ck['swap_count']
            del ck
            log(root,'resume',step=start)
    else:
        atomic(root/'manifest.json',manifest)
        log(root,'init',identity=manifest['identity'],params=info['params'])
    ref_rows={v['epoch']:v for v in map(json.loads,(parent/'events.jsonl').read_bytes().splitlines()) if v['event']=='coverage'}
    loader=OrderedImages(ds,cfg,30,4,SEED)
    for ep in range(start//STEPS,4):
        order=shuffled(fit,SEED+ep+1)
        names=[ds.samples[i].file_name for i in order]
        pos=max(0,(start-ep*STEPS)*30)
        head.train()
        nets.train()
        for j,b in enumerate(loader.order(order[pos:]),pos//30):
            n=check_batch_names([b],names,pos)
            t=ep*STEPS+j+1
            x=ref.encode(dino,b).float()
            aligned=x if not ep else register(ref.encode(dino,{'image':b['image'].flip(-1)}).float())
            g=torch.as_tensor(groups[order[pos:pos+n]],device=x.device)
            audit=j==0 or t==STEPS+2
            diag,paths,schedule,count=step(f,d,ex,head,nets,optim,x,aligned,g,truth(b).cuda(),t,audit)
            swap_count+=int(count)
            pos+=n
            if j%60==0 or audit or pos==len(fit):
                log(root,'update',epoch=ep+1,n=pos,step=t,paths=paths,schedule=schedule,swap_count=swap_count,
                    diag={k:v.tolist() for k,v in diag.items()},peak_mib=torch.cuda.max_memory_reserved()//2**20)
            if pos==len(fit):
                q=ref_rows[ep+1]
                states=hashes()
                check(digest_state(head.state_dict())==q['head'] and object_sha256(order)==q['order'],'Control drift')
                check(len(set(states.values()))==(1 if ep==0 else len(nets)),'Arm pairing drift')
                log(root,'coverage',epoch=ep+1,n=pos,step=t,order=q['order'],head=q['head'],branches=states)
            if t in (1,STEPS+1) or j%100==99 or pos==len(fit):
                verify_space(root,opt)
                atomic(path,dict(identity=manifest['identity'],step=t,head=head.state_dict(),nets=nets.state_dict(),
                                 optimizer=optim.state_dict(),swap_count=swap_count))
        check(pos==len(fit),'Incomplete epoch')
    weights=digest_state([head.state_dict(),nets.state_dict()])
    ck=load(path)
    check(ck['identity']==manifest['identity'] and ck['step']==4*STEPS and digest_state([ck['head'],ck['nets']])==weights,
          'Final checkpoint')
    head.load_state_dict(ck['head'])
    nets.load_state_dict(ck['nets'])
    del ck
    static={k:torch.zeros((3,1,3600,1),device='cuda',dtype=torch.float64) for k in ('mabi','swap')}
    files={tag:evaluate(root,tag,d,ref,head,nets,dino,loader,ds,ids,groups,parent,static)
           for tag,ids in [('cal',cal),('seen',shuffled(fit,SEED+101)[:len(cal)]),('outer',outer)]}
    check(digest_state([head.state_dict(),nets.state_dict()])==weights and digest_state(dino.state_dict())==m['backbone'],
          'Evaluation changed model')
    atomic(root/'COMPLETE.json',dict(identity=manifest['identity'],files=files,weights=weights,test=False,n=len(outer),
                                    steps=4*STEPS,checkpoint=file_sha256(path),swap_count=swap_count))
    log(root,'complete',n=len(outer),steps=4*STEPS,weights=weights)


if __name__=='__main__':
    import msvcrt
    from fate_oia.engine.ci26_base import log
    parser=argparse.ArgumentParser()
    for key in ('root','source','exchange','addon','fork'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    args.root.mkdir(exist_ok=args.resume)
    with (args.root/'lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            trainer(**vars(args))
        except Exception as exc:
            log(args.root,'failed',error=type(exc).__name__,message=str(exc)[:500])
            raise
