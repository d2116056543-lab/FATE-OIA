"""Two training pipelines crossed with two evaluation pipelines on one frozen 45x80 grid."""
import argparse
import copy
import importlib.util
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch import nn


SEED,STEPS=282113,389
DESIGN=dict(old=[360,640],direct=[630,1120],grid=[45,80],depth=[3,7,12],views=1,local=False,
            lr=.00075,wd=.03,rank=.2,resize='PIL bilinear full-frame, same ImageNet normalization',
            threshold='old head calibration; independent train-side cuts as secondary',
            gate=dict(ap=.003,macro=.003,reason=-.002,transfer=.4))


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def direct(ds):
    out=copy.copy(ds)
    t=ds.transform
    require((t.image_height,t.image_width)==(360,640) and t.normalize and not t.return_meta,'Unexpected input')
    out.transform=replace(t,image_height=630,image_width=1120,patch_size=14)
    return out


@torch.no_grad()
def encode(backbone,img,ref):
    require(img.shape[1:] in ((3,360,640),(3,630,1120)) and not backbone.training,'Bad source shape')
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=img.is_cuda):
        state=backbone.prepare(img)
        levels=[]
        for i,block in enumerate(backbone.blocks,1):
            state=block(state)
            if i in (3,7,12):
                levels.append(backbone.norm(state)[:,5:])
    raw=ref.reducer(torch.stack(levels,1)).float()
    require(raw.shape==(len(img),144,25,1152) and not raw.requires_grad,'Grid changed')
    return raw


@torch.no_grad()
def evaluate(root,tag,heads,backbone,ref,loaders,ds,idx,groups,parent):
    from fate_oia.engine.ci26_base import log,truth
    from fate_oia.engine.ci27_replay import atomic_npz
    from fate_oia.engine.train_ci26 import check_batch_names
    items={}
    names=[ds.samples[i].file_name for i in idx]
    for view,loader in loaders.items():
        pos=0
        rows={}
        for batch in loader.order(idx):
            n=check_batch_names([batch],names,pos)
            raw=encode(backbone,batch['image'].cuda(non_blocking=True),ref)
            for name,head in heads.items():
                rows.setdefault(name+'_'+view,[]).append(head(raw)['z'].cpu().numpy())
            rows.setdefault('y',[]).append(truth(batch).bool().numpy())
            pos+=n
            if pos%900==0 or pos==len(idx):
                log(root,'eval',n=pos,tag=tag,view=view)
            del raw
        arr={k:np.concatenate(v) for k,v in rows.items()}
        require(pos==len(idx) and ('y' not in items or np.array_equal(arr['y'],items['y'])),'Unpaired labels')
        items.update(arr)
    items.update(names=np.array(names),idx=np.array(idx),group=groups[idx])
    with np.load(parent/(tag+'.npz'),allow_pickle=False) as old:
        require(all(np.array_equal(items[k],old[k]) for k in ('idx','group','names','y')) and
                np.array_equal(items['old_old'],old['reg12']),'Archived RGB baseline drift')
    require(all(np.isfinite(v).all() for k,v in items.items() if k!='names'),'Incomplete RGB outputs')
    h=atomic_npz(root/(tag+'.npz'),**items)
    log(root,'paired',tag=tag,n=len(idx),exact=True)
    return h


def run(root,paths,scout,resume):
    from fate_oia.engine.ci26_base import OrderedImages,atomic,digest_state,file_sha256,load,log,object_sha256,truth
    from fate_oia.engine.train_ci26 import shuffled,check_batch_names,verify_space
    spec=importlib.util.spec_from_file_location('scout',scout)
    helper=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    parent,tm,te,deps,mods,cfg,opt,ds,backbone,nets,groups,fit,cal,outer=helper.context(paths)
    d,ex,ref,trunk=mods
    require(helper.read(Path('../ci28_scout01/manifest.json'))['script']==file_sha256(scout) and
            file_sha256(parent/'last.pth')==helper.CHECKPOINT,'Changed parent')
    current=nn.ModuleDict({'new':copy.deepcopy(nets['reg12'])})
    optim=torch.optim.AdamW(current.parameters(),lr=.00075,weight_decay=.03)
    ck=load(parent/'last.pth')
    require(ck['identity']==helper.PILOT and ck['step']==1556 and digest_state(ck['nets'])==te['weights'],'Baseline state')
    nets.load_state_dict(ck['nets'])
    old=nets['reg12'].eval().requires_grad_(False)
    del ck,nets
    refs=[json.loads(r) for r in (parent/'events.jsonl').read_bytes().splitlines() if b'"event":"coverage"' in r]
    init=digest_state(current['new'].state_dict())
    require(len(refs)==4 and digest_state(old.state_dict())==refs[-1]['weights']['reg12'] and init==tm['initial'][1],
            'Wrong starting state')
    m=dict(source=tm['source'],scan=tm['scan'],script=file_sha256(Path(__file__)),scout=file_sha256(scout),
           parent=tm['identity'],modules=deps,design=DESIGN,seed=SEED,steps=STEPS,epochs=4,params=tm['params'],
           test=False,feature_cache=False,initial=init,backbone=tm['backbone'],weight_sha=tm['weight_sha'],
           batch=30,fit=len(fit),cal=len(cal),outer=len(outer),split=tm['split'],control=helper.CHECKPOINT)
    m['identity']=object_sha256(m)
    verify_space(root,opt)
    start=0
    last=root/'last.pth'
    if resume:
        require(helper.read(root/'manifest.json')==m and not (root/'COMPLETE.json').exists(),'Invalid recovery')
        if last.exists():
            ck=load(last)
            require(ck['identity']==m['identity'] and 0<ck['step']<=1556,'State mismatch')
            start=ck['step']
            current.load_state_dict(ck['nets'])
            optim.load_state_dict(ck['optimizer'])
            del ck
            log(root,'resume',step=start)
    else:
        atomic(root/'manifest.json',m)
        log(root,'init',identity=m['identity'],params=tm['params'])
    high=direct(ds)
    cfg['data']['prefetch_factor']=1
    loader=OrderedImages(high,cfg,30,4,SEED)
    for ep in range(start//STEPS,4):
        order=shuffled(fit,SEED+ep+1)
        names=[ds.samples[i].file_name for i in order]
        pos=max(0,(start-ep*STEPS)*30)
        current.train()
        for j,batch in enumerate(loader.order(order[pos:]),pos//30):
            n=check_batch_names([batch],names,pos)
            t=ep*STEPS+j+1
            image=batch['image'].cuda(non_blocking=True)
            require(image.shape[1:]==(3,630,1120),'Intermediate resize still active')
            raw=encode(backbone,image,ref)
            if t==1:
                orig=torch.stack([ds[i]['image'] for i in order[:n]]).cuda()
                before=torch.nn.functional.interpolate(orig,size=(630,1120),mode='bicubic',align_corners=False,antialias=True)
                low=encode(backbone,orig,ref)
                require(torch.equal(low,backbone(orig,ref)['reg12']) and not torch.equal(low,raw),'Bad control')
                log(root,'preflight',n=n,exact=True,shape=list(raw.shape),normalized_delta=float((before-image).abs().mean()),
                    raw_delta=float((low-raw).abs().mean()))
                del orig,before,low
            lr,diag=trunk.step(d,ex,current,optim,{'new':raw},truth(batch).cuda(),t)
            pos+=n
            if j%60==0 or pos==len(order):
                q=diag['new']
                require(torch.isfinite(q).all() and (q>0).all(),'Gradient check')
                log(root,'update',epoch=ep+1,n=pos,step=t,lr=lr,diag=q.tolist(),peak_mib=torch.cuda.max_memory_reserved()//2**20)
            del raw,image
            if pos==len(fit):
                h=digest_state(current['new'].state_dict())
                require(object_sha256(order)==refs[ep]['order'] and h!=refs[ep]['weights']['reg12'],'Invalid contrast')
                log(root,'coverage',step=t,n=pos,epoch=ep+1,order=refs[ep]['order'],weights=h)
            if t==1 or j%100==99 or pos==len(order):
                verify_space(root,opt)
                atomic(last,dict(identity=m['identity'],step=t,nets=current.state_dict(),optimizer=optim.state_dict()))
        require(pos==11646,'Coverage')
    weights=digest_state(current.state_dict())
    ck=load(last)
    require(ck['identity']==m['identity'] and ck['step']==1556 and digest_state(ck['nets'])==weights,'Journal drift')
    current.load_state_dict(ck['nets'])
    del ck
    current.eval()
    loaders={'new':loader,'old':OrderedImages(ds,cfg,30,2,SEED)}
    heads={'old':old,'new':current['new']}
    seen=shuffled(fit,SEED+101)[:len(cal)]
    files={k:evaluate(root,k,heads,backbone,ref,loaders,ds,ix,groups,parent)
           for k,ix in [('cal',cal),('seen',seen),('outer',outer)]}
    require(digest_state(current.state_dict())==weights and digest_state(old.state_dict())==refs[-1]['weights']['reg12']
            and digest_state(backbone.state_dict())==te['backbone'],'Weights changed')
    atomic(root/'COMPLETE.json',dict(identity=m['identity'],test=False,n=3124,steps=1556,weights=weights,
           files=files,checkpoint=file_sha256(last)))
    log(root,'complete',n=3124,steps=1556,weights=weights)


if __name__=='__main__':
    import msvcrt
    parser=argparse.ArgumentParser()
    for k in ('root','scout','source','exchange','addon','trunk'):
        parser.add_argument('--'+k,required=True,type=Path)
    parser.add_argument('--resume',action='store_true')
    args=vars(parser.parse_args())
    root,resume,scout=args.pop('root'),args.pop('resume'),args.pop('scout')
    root.mkdir(exist_ok=resume)
    with (root/'lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            run(root,args,scout,resume)
        except Exception as exc:
            from fate_oia.engine.ci26_base import log
            log(root,'failed',error=type(exc).__name__,message=str(exc)[:550])
            raise
