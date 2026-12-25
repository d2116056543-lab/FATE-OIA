"""Matched frozen visual transfer. Same RGB and 45x80 content grid, no feature files."""
import argparse
import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import urllib.request

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


URL='https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_reg4_pretrain.pth'
SHA='f433177089a681826f849f194ece3bb48f4d63fb38d32fc837e3dc7a4e5641fb'
LENGTH=88291785
ARMS=('reg11','reg12')
SEED=282113
STEPS=389
DESIGN=dict(spatial=[45,80],input=[360,640],resampled=[630,1120],layer_sets=[[3,7,11],[3,7,12]],
            register_tokens=4,rank=.20,lr=.00075,wd=.03,epochs=4,steps=STEPS,
            purpose='Backbone package and depth control. No extra image detail, no active acquisition claim.')


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    return json.loads(path.read_bytes())


def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def verified(p):
    return p.is_file() and p.stat().st_size==LENGTH and hashlib.sha256(p.read_bytes()).hexdigest()==SHA


def provision(path):
    if not path.exists():
        temp=path.with_suffix('.pth.part')
        start=temp.stat().st_size if temp.exists() else 0
        if start<LENGTH:
            request=urllib.request.Request(URL,headers={'Range':'bytes=%d-'%start} if start else {})
            with urllib.request.urlopen(request,timeout=45) as r:
                require(r.geturl().startswith('https://') and r.status in (200,206),'Unexpected public download')
                if r.status==206:
                    require(r.headers.get('Content-Range','').startswith('bytes %d-'%start),'Bad offset')
                with temp.open('ab' if r.status==206 else 'wb') as f:
                    for chunk in iter(lambda:r.read(1024*1024),b''):
                        f.write(chunk)
                        if f.tell()%(8*1024**2)==0:
                            print('PUBLIC_BYTES',f.tell(),flush=True)
        require(verified(temp) and not path.exists(),'Unverified weight file')
        temp.replace(path)
    require(verified(path),'Public checkpoint changed')
    print('PUBLIC_READY',SHA,flush=True)


class Scale(nn.Module):
    def __init__(self):
        super().__init__()
        self.gamma=nn.Parameter(torch.ones(384))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1=nn.LayerNorm(384,eps=1.e-6)
        self.norm2=nn.LayerNorm(384,eps=1.e-6)
        self.attn=nn.Module()
        self.attn.qkv=nn.Linear(384,1152)
        self.attn.proj=nn.Linear(384,384)
        self.ls1,self.ls2=Scale(),Scale()
        self.mlp=nn.Module()
        self.mlp.fc1=nn.Linear(384,1536)
        self.mlp.fc2=nn.Linear(1536,384)

    def forward(self,x):
        b,n,_=x.shape
        q,k,v=self.attn.qkv(self.norm1(x)).reshape(b,n,3,6,64).permute(2,0,3,1,4).unbind()
        mix=F.scaled_dot_product_attention(q,k,v,dropout_p=0.).transpose(1,2).reshape_as(x)
        x=x+self.attn.proj(mix)*self.ls1.gamma
        return x+self.mlp.fc2(F.gelu(self.mlp.fc1(self.norm2(x))))*self.ls2.gamma


class RegSmall(nn.Module):
    def __init__(self,path):
        super().__init__()
        require(verified(path),'Unknown weight digest')
        self.patch_embed=nn.Module()
        self.patch_embed.proj=nn.Conv2d(3,384,14,stride=14)
        self.cls_token=nn.Parameter(torch.zeros(1,1,384))
        self.register_tokens=nn.Parameter(torch.zeros(1,4,384))
        self.mask_token=nn.Parameter(torch.zeros(1,384))
        self.pos_embed=nn.Parameter(torch.zeros(1,1370,384))
        self.blocks=nn.ModuleList(Block() for _ in range(12))
        self.norm=nn.LayerNorm(384,eps=1.e-6)
        self.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
        self.eval().requires_grad_(False)

    def prepare(self,img,size=(45,80)):
        # Match effective pitch of the old 8x8 grid. No higher-resolution pixels are supplied.
        up=F.interpolate(img.float(),size=(14*size[0],14*size[1]),mode='bicubic',align_corners=False,antialias=True)
        x=self.patch_embed.proj(up).flatten(2).transpose(1,2)
        base=self.pos_embed[:,1:].transpose(1,2).reshape(1,384,37,37)
        pos=F.interpolate(base,size=size,mode='bicubic',align_corners=False,antialias=True).flatten(2).transpose(1,2)
        cls=self.cls_token+self.pos_embed[:,:1]
        return torch.cat([cls.expand(len(x),-1,-1),self.register_tokens.expand(len(x),-1,-1),x+pos],1)

    @torch.no_grad()
    def forward(self,img,ref):
        require(img.shape[1:]==(3,360,640),'Changed common input')
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=img.is_cuda):
            state=self.prepare(img)
            levels={}
            for i,block in enumerate(self.blocks,1):
                state=block(state)
                if i in (3,7,11,12):
                    levels[i]=self.norm(state)[:,5:]
        return {name:ref.reducer(torch.stack([levels[3],levels[7],levels[i]],1)).float()
                for name,i in zip(ARMS,(11,12))}


def build(d,ex,ref,exchange,spec,device):
    counts=np.asarray(spec['counts'])
    freq=torch.tensor(counts/counts.sum(),dtype=torch.float32)
    head=d.build(ex,exchange,torch.tensor(spec['priors']),freq,ref.polarities())['open']['field']
    nets=nn.ModuleDict({k:copy.deepcopy(head) for k in ARMS}).to(device)
    return nets,torch.optim.AdamW(nets.parameters(),lr=.00075,weight_decay=.03)


def step(d,ex,nets,opt,fields,y,t):
    frac=t/(STEPS*4)
    lr=.00075*min(1.,frac/.08)*(.55+.45*math.cos(math.pi*max(0.,frac-.08)/.92))
    opt.param_groups[0]['lr']=lr
    opt.zero_grad(set_to_none=True)
    diag={}
    for arm,head in nets.items():
        pred=head(fields[arm])
        loss=d.losses(pred,y,head.prior)[0].mean()+.20*ex.ranking(pred['z'],y)
        loss.backward()
        reasons=[*head.r.parameters(),head.bias]
        skip=set(map(id,reasons))
        actions=[p for p in head.parameters() if id(p) not in skip]
        norm=[nn.utils.clip_grad_norm_(p,1.,error_if_nonfinite=True) for p in (actions,reasons)]
        diag[arm]=torch.stack([loss.detach(),*norm])
    opt.step()
    return lr,diag


@torch.no_grad()
def evaluate(root,tag,nets,backbone,ref,images,ds,idx,groups):
    from fate_oia.engine.ci26_base import truth,log
    from fate_oia.engine.ci27_replay import atomic_npz
    from fate_oia.engine.train_ci26 import check_batch_names
    nets.eval()
    names=[ds.samples[i].file_name for i in idx]
    rows,pos={},0
    for batch in images.order(idx):
        n=check_batch_names([batch],names,pos)
        fields=backbone(batch['image'].cuda(non_blocking=True),ref)
        out={k:net(fields[k])['z'] for k,net in nets.items()}
        out['y']=truth(batch).bool()
        for k,v in out.items():
            rows.setdefault(k,[]).append(v.cpu().numpy())
        pos+=n
        if pos%900==0 or pos==len(idx):
            log(root,'eval',tag=tag,n=pos)
    arr={k:np.concatenate(v) for k,v in rows.items()}
    require(pos==len(idx) and all(np.isfinite(v).all() for v in arr.values()),'Evaluation incomplete')
    return atomic_npz(root/(tag+'.npz'),idx=np.array(idx),group=groups[idx],names=np.array(names),**arr)


def trainer(root,source,exchange,addon,resume,weight):
    from fate_oia.engine.ci26_base import OrderedImages,atomic,digest_state,file_sha256,load,log,object_sha256,seed_all,truth
    from fate_oia.engine.ci27_data import data,load_plan,split_indices
    from fate_oia.engine.train_ci26 import source_id,shuffled,check_batch_names,verify_space
    parent=Path('../ci28_demand02')
    m,end=[read(parent/k) for k in ('manifest.json','COMPLETE.json')]
    spec=read(Path('../ci28_exchange01/manifest.json'))
    scan=Path('../ci27_scan01/data.json')
    require(m['identity']==end['identity'] and spec['identity']==m['parent'] and not end['test'] and
            m['seed']==SEED and m['source']==source_id() and m['scan']==file_sha256(scan) and
            m['ref']==file_sha256(source) and m['exchange']==file_sha256(exchange) and m['addon']==file_sha256(addon)
            and all(file_sha256(parent/(k+'.npz'))==v for k,v in end['files'].items()),'Reference mismatch')
    ex,d=module(exchange,'exchange'),module(addon,'demand')
    ref=ex.load_source(source)
    cfg,opt,ds,_=data()
    g,split=load_plan(scan,ds)
    groups=np.unique(g,return_inverse=True)[1].reshape(-1)
    fit,cal,outer=split_indices(g,split,4)
    fit=sorted(set(fit)-set(cal))
    outer=shuffled(outer,23275)
    require([len(fit),len(cal),len(outer)]==[11646,1312,3124] and
            [object_sha256(x) for x in (fit,cal,outer)]==m['split'],'Membership or order mismatch')
    backbone=RegSmall(weight).cuda()
    public=digest_state(backbone.state_dict())
    seed_all(SEED)
    nets,optim=build(d,ex,ref,exchange,spec,'cuda')
    initial=[digest_state(net.state_dict()) for net in nets.values()]
    require(len(set(initial))==1,'Different starts')
    info=dict(script=file_sha256(Path(__file__)),source=m['source'],ref=m['ref'],exchange=m['exchange'],
        addon=m['addon'],parent=m['identity'],scan=m['scan'],split=m['split'],backbone=public,weight_sha=SHA,
        test=False,feature_cache=False,batch=30,seed=SEED,steps=STEPS,epochs=4,fit=len(fit),cal=len(cal),
        outer=len(outer),arms=list(ARMS),initial=initial,params=sum(p.numel() for p in nets['reg11'].parameters()),
        design=DESIGN,selection='final only; no test',url=URL)
    key=object_sha256(info)
    manifest=dict(identity=key,**info)
    ckfile=root/'last.pth'
    verify_space(root,opt)
    start=0
    if resume:
        require(read(root/'manifest.json')==manifest and not (root/'COMPLETE.json').exists(),'Resume protocol')
        if ckfile.exists():
            ck=load(ckfile)
            require(ck['identity']==key and 0<ck['step']<=4*STEPS,'Resume identity')
            nets.load_state_dict(ck['nets'])
            optim.load_state_dict(ck['optimizer'])
            start=ck['step']
            del ck
            log(root,'resume',step=start)
    else:
        atomic(root/'manifest.json',manifest)
        log(root,'init',identity=key,public=public,params=info['params'],initial=initial)
    images=OrderedImages(ds,cfg,30,4,SEED)
    reference=[json.loads(r) for r in (parent/'events.jsonl').read_bytes().splitlines() if b'"event":"coverage"' in r]
    for ep in range(start//STEPS,4):
        order=shuffled(fit,SEED+ep+1)
        names=[ds.samples[i].file_name for i in order]
        pos=max(0,(start-ep*STEPS)*30)
        nets.train()
        for j,batch in enumerate(images.order(order[pos:]),pos//30):
            t=ep*STEPS+j+1
            n=check_batch_names([batch],names,pos)
            fields=backbone(batch['image'].cuda(non_blocking=True),ref)
            if j==0:
                x,z=fields.values()
                require(x.shape==(n,144,25,1152) and torch.equal(x[...,:768],z[...,:768]) and
                        not torch.equal(x[...,768:],z[...,768:]) and not x.requires_grad and not z.requires_grad,'Layer contrast')
                log(root,'contrast',epoch=ep+1,step=t,depth_delta=float((x[...,768:]-z[...,768:]).abs().mean()))
                del x,z
            lr,diag=step(d,ex,nets,optim,fields,truth(batch).cuda(),t)
            pos+=n
            if j%60==0 or pos==len(order):
                require(all((v>0).all() and torch.isfinite(v).all() for v in diag.values()),'Invalid gradients')
                log(root,'update',epoch=ep+1,n=pos,step=t,lr=lr,diag={k:v.tolist() for k,v in diag.items()},
                    peak_mib=torch.cuda.max_memory_reserved()//2**20)
            del fields
            if pos==len(fit):
                weights={k:digest_state(h.state_dict()) for k,h in nets.items()}
                require(object_sha256(order)==reference[ep]['order'] and len(set(weights.values()))==2,'Coverage or unchanged branch')
                log(root,'coverage',epoch=ep+1,n=pos,step=t,order=object_sha256(order),weights=weights)
            if t==1 or j%100==99 or pos==len(fit):
                verify_space(root,opt)
                atomic(ckfile,dict(identity=key,step=t,nets=nets.state_dict(),optimizer=optim.state_dict()))
        require(pos==len(fit),'Coverage')
    weights=digest_state(nets.state_dict())
    ck=load(ckfile)
    require(ck['identity']==key and ck['step']==4*STEPS and digest_state(ck['nets'])==weights,'Checkpoint mismatch')
    nets.load_state_dict(ck['nets'])
    del ck
    seen=shuffled(fit,SEED+101)[:len(cal)]
    files={tag:evaluate(root,tag,nets,backbone,ref,images,ds,idx,groups)
           for tag,idx in [('cal',cal),('seen',seen),('outer',outer)]}
    require(digest_state(nets.state_dict())==weights and digest_state(backbone.state_dict())==public,'Weights changed')
    atomic(root/'COMPLETE.json',dict(identity=key,files=files,steps=4*STEPS,n=len(outer),test=False,weights=weights,
           backbone=public,checkpoint=file_sha256(ckfile)))
    log(root,'complete',steps=4*STEPS,n=len(outer),weights=weights)


if __name__=='__main__':
    import msvcrt
    parser=argparse.ArgumentParser()
    for arg in ('root','source','exchange','addon'):
        parser.add_argument('--'+arg,type=Path)
    parser.add_argument('--weight',type=Path,default=Path('../dinov2_vits14_reg4_pretrain.pth'))
    parser.add_argument('--provision',action='store_true')
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    if args.provision:
        provision(args.weight)
        raise SystemExit(0)
    del args.provision
    require(all(v is not None for v in vars(args).values()) and verified(args.weight),'Incomplete arguments or missing public trunk')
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
