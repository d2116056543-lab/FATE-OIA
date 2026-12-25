"""Train-only counterfactual visual learning on a shared, source-held RGB screen."""
import argparse
import copy
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


SEED,STEPS,K=282113,389,256
ARMS=('base','gemini','paired','soft','random','post','balanced')
DESIGN=dict(k=K,arms=list(ARMS),weight=.25,temp=.1,epochs=4,warmup=1,stage='linear in epoch 2',
    labels='maximum action Hamming; balanced: one-to-one cyclic max(total+2*minimum action count); cross-group opposite bits only',
    credit='gemini/paired: nonnegative read gain * sigmoid(sum/.1); other treatments: .25+.5*sigmoid(sum/.1)',
    gradients='gemini: real only; all other treatments: both sides with opposite labels; head fixed for auxiliary',
    views='original and .75 original+.25 remapped mirror logits; reasons original only',
    selection='SWA epochs 2 to 4; final only; cut on 1312 calibration; no official test',
    gate=dict(action_ap=.004,front_ap=.003,action_macro=0.,fixed_macro=0.,same_reason=-.003,
              reason_macro=-.0025,reason_micro=-.002,reason_ap=-.003,address=.002))


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def read(p):
    return json.loads(p.read_bytes())


def module(path,key):
    spec=importlib.util.spec_from_file_location(key,path)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def raster(tile):
    cell=tile//25
    return (cell//16*5+tile%25//5)*80+cell%16*5+tile%5


@torch.no_grad()
def pairing(y,groups,balanced=False):
    different=y[:,None,:4]!=y[None,:,:4]
    eligible=groups[:,None]!=groups[None,:]
    if balanced and len(y)>1:
        rows=torch.arange(len(y),device=y.device)
        cycles=(rows[None,:]+rows[1:,None])%len(y)
        valid=eligible[rows,cycles].all(1)
        counts=different[rows,cycles].sum(1)
        score=counts.sum(1)+2*counts.amin(1)
        idx=cycles[score.masked_fill(~valid,-1).argmax()]
    else:
        idx=different.sum(-1).masked_fill(~eligible,-1).argmax(1)
    mask=(y[:,:4]!=y[idx,:4])&(groups!=groups[idx])[:,None]
    return idx,mask


@torch.no_grad()
def address(st,ex,reader,raw,first,second,t,random=False):
    if random:
        gen=torch.Generator(device=raw.device).manual_seed(SEED+990000+t)
        return torch.rand(len(raw),3600,device=raw.device,generator=gen).topk(K,1).indices
    cells=torch.cat((first,second),1)
    s,_=st.local_scores(reader.a,ex.pick(raw,cells))
    # The exact shape and mass of stable_content, normalized per action slot.
    mean=s.mean(-1,keepdim=True)
    centered=s-mean
    shape=centered*torch.rsqrt(1.+centered.square().mean(-1,keepdim=True))
    mass=(2.*torch.tanh(mean/2.)).exp()*shape.softmax(-1)
    p=mass.transpose(1,2).flatten(2)
    score=F.normalize(p,p=1,dim=-1).mean(1)
    tiles=(cells[:,:,None]*25+torch.arange(25,device=raw.device)).flatten(1)
    return tiles.gather(1,score.topk(K,1).indices)


def visual(head,raw,tile):
    a=head.a
    with torch.no_grad():
        w=(a.query@a.key).transpose(0,1)*a.layers.softmax(-1)[:,:,None]
        loc=F.linear(head.geo,a.loc)[tile]
    scores=F.linear(raw,w.flatten(1)/8.)+loc
    att=(scores/2.5).transpose(1,2).softmax(-1)
    params={k:p.detach() for k,p in a.value.named_parameters()}
    node=torch.func.functional_call(a.value,params,(att@raw,))
    logits=(node*a.readout.detach()).sum(-1)
    return logits[:,:4]+logits[:,4:]@head.residual.detach().T


def slice7(backbone,tail,cache,rows,tile):
    h,shallow=cache
    indices=(rows[:,None],raster(tile))
    x=h[:,1:][indices]
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=x.is_cuda):
        for block in tail:
            x=block(x)
        deep=backbone.norm(x)
    return torch.cat([shallow[0][indices],shallow[1][indices],deep],-1).float()


def contrast(real,foreign,y,mask,before,after,mode):
    def bce(v):
        return F.binary_cross_entropy_with_logits(v,y,reduction='none')
    with torch.no_grad():
        change=bce(before)-bce(after)
        gap=bce(foreign)-bce(real)
        belief=((change+gap)/DESIGN['temp']).sigmoid()
        hard=(change>=0)&mask
        weight=hard*belief if mode in ('gemini','paired') else mask*(.25+.5*belief)
        err=(before>=0)!=(y>0)
        diag=torch.stack([mask.sum(0),hard.sum(0),weight.sum(0),(mask&err).sum(0),
                          (weight*err).sum(0),(weight*(change<0)).sum(0),
                          ((real-foreign).abs()*mask).sum(0)])
    # A shared additive position bias cancels in the backward pass only with both gradients.
    diff=real-(foreign.detach() if mode=='gemini' else foreign)
    return (weight*bce(diff)).mean(),diag


def extra(mods,mode,backbone,net,tail,cache,raw,scene,y,groups,t,audit):
    full,d,ex,ref,st,joint,adapt=mods
    rows=torch.arange(len(y),device=y.device)
    other,mask=pairing(y,groups,mode=='balanced')
    if mode=='balanced':
        check((groups!=groups[other]).all(),'No cross-group cycle')
    with torch.no_grad():
        netview={'field':lambda _:scene,'reader':net['reader']}
        detached=raw.detach()
        _,_,i,j,*_,out=d.plan(ex,netview,detached,detached.mean(2),1.,0.)
        tile=address(st,ex,net['reader'],detached,i,j,t,mode=='random')
        if audit:
            check(tile.shape==(len(y),K) and (tile.sort(1).values.diff(dim=1)>0).all(),'Invalid local subset')
            if mode!='random':
                check(((tile[:,:,None]//25)==torch.cat((i,j),1)[:,None]).any(-1).all(),'Outside read support')
            check(not (mask&(groups==groups[other])[:,None]).any(),'Same-source negative')
    def read_view(idx):
        x=raw.flatten(1,2)[idx[:,None],tile] if mode=='post' else slice7(backbone,tail,cache,idx,tile)
        return visual(net['field'],x,tile)
    real=read_view(rows)
    with torch.set_grad_enabled(mode!='gemini'):
        foreign=read_view(other)
    loss,diag=contrast(real,foreign,y[:,:4],mask,scene['z'][:,:4],out['z'][:,:4],mode)
    if audit:
        q=[real]+([foreign] if mode!='gemini' else [])
        grad=torch.autograd.grad(loss,q+list(net.parameters()),allow_unused=True,retain_graph=True)
        check(all(v is None for v in grad[len(q):]),'Auxiliary leaked to readout or reason head')
        check((grad[0][~mask]==0).all() and (grad[0]*(2*y[:,:4]-1)<=0).all(),'Invalid positive/negative gradient')
        if len(q)==2:
            check(torch.equal(grad[0],-grad[1]),'Unbalanced donor gradient')
    return loss,diag.detach()


def update(mods,mode,backbone,model,opt,cache,y,groups,t,audit):
    full,d,ex,ref,st,joint,adapt=mods
    net,tail=model['net'],model['tail']
    net.train()
    tail.eval()
    opt.zero_grad(set_to_none=True)
    lr,tail_lr,ramp=joint.schedule(t)
    for group,rate in zip(opt.param_groups,[lr,tail_lr]):
        group['lr']=rate
    active=t>STEPS
    raw=joint.finish(ref,backbone,tail if active else backbone.blocks[7:11],cache)
    scene=net['field'](raw)
    donor=ref.nearest(scene['z'].detach().sigmoid(),groups)
    rng=torch.Generator(device=raw.device).manual_seed(SEED+99000+t)
    noise=-torch.empty(len(y),144,device=y.device).exponential_(generator=rng).log()
    split={'field':lambda _:scene,'reader':net['reader']}
    local=raw.detach()
    main,diag=d.train(ex,'route',split,local,local.mean(2),y,donor,noise,int(active),audit)
    paths={}
    delta=main.new_zeros(())
    mass=main.new_zeros(7,4)
    if active and mode!='base':
        amount,mass=extra(mods,mode,backbone,net,tail,cache,raw,scene,y,groups,t,audit)
        delta=amount*(DESIGN['weight']*ramp)
    if active and audit:
        params=[b.attn.qkv.weight for b in tail]
        paths['global']=joint.check_paths(scene,net['field'],tail,y,d)
        grad=torch.autograd.grad(main,params,retain_graph=True)
        if mode=='base':
            other=torch.autograd.grad(main,params,retain_graph=True)
            paths['repeat_abs']=[float((u-v).abs().max()) for u,v in zip(grad,other)]
        else:
            aug=torch.autograd.grad(delta,params,retain_graph=True)
            paths['relative']=[float(a.norm()/b.norm().clamp_min(1.e-12)) for a,b in zip(aug,grad)]
            paths['cosine']=[float(F.cosine_similarity(a.flatten(),b.flatten(),dim=0)) for a,b in zip(aug,grad)]
            check(all(torch.isfinite(a).all() and a.norm()>0 for a in aug),'Untrained auxiliary tail')
    (main+delta).backward()
    norms=[nn.utils.clip_grad_norm_(p,1.,error_if_nonfinite=True) for p in d.buckets(net)]
    if active:
        norms.append(nn.utils.clip_grad_norm_(tail.parameters(),1.,error_if_nonfinite=True))
    else:
        check(not any(p.grad is not None for p in tail.parameters()),'Tail warmup leak')
        norms.append(delta.new_zeros(()))
    if audit:
        check(not any(p.grad is not None for p in backbone.parameters()),'Public encoder updated')
        check(all(q>0 for q in norms[:5]) and bool(norms[-1]>0)==active,'Reader or visual ownership')
    opt.step()
    return torch.cat([diag,torch.stack([main.detach(),delta.detach(),*norms])]),mass,paths


@torch.no_grad()
def evaluate(root,tag,mods,backbone,models,loader,ds,ids,groups,parent):
    from fate_oia.engine.ci26_base import log,truth
    from fate_oia.engine.ci27_replay import atomic_npz
    from fate_oia.engine.train_ci26 import check_batch_names
    full,d,ex,ref,st,joint,adapt=mods
    names=[ds.samples[i].file_name for i in ids]
    pos,rows=0,{}
    for batch in loader.order(ids):
        n=check_batch_names([batch],names,pos)
        im=batch['image'].cuda(non_blocking=True)
        results={'y':truth(batch).bool()}
        for flip in (False,True):
            cache=joint.prefix(backbone,im.flip(-1) if flip else im)
            for key,model in models.items():
                model.eval()
                raw=joint.finish(ref,backbone,model['tail'],cache)
                pred=full.predict(d,ex,model['net'],raw,True)
                for field in ('z','prior','global_z','first','direct','initial','chosen','pre'):
                    v=pred[field]
                    col=key+('_flip' if flip else '')+'_'+field
                    results[col]=v[:,:4] if flip and v.shape[1]==25 else v
                if not flip and tag=='outer':
                    # Same addresses, replace the second read only with another source.
                    g=torch.as_tensor(groups[ids[pos:pos+n]],device=raw.device)
                    other=ref.nearest(pred['global_z'].sigmoid(),g)
                    results[key+'_donor_idx']=other
                    _,_,_,j,p,_,_,_,mask,_,_=d.plan(ex,model['net'],raw,raw.mean(2),1.,0.)
                    reader=model['net']['reader']
                    check(torch.equal(j,pred['chosen']),'Read changed at fixed weights')
                    wrong=reader.update(p,reader.content(raw[other[:,None],j]),1,mask)
                    results[key+'_foreign']=wrong['z']
        for name,value in results.items():
            rows.setdefault(name,[]).append(value.cpu().numpy())
        pos+=n
        if pos%900==0 or pos==len(ids):
            log(root,'eval',tag=tag,n=pos)
    arr={k:np.concatenate(v) for k,v in rows.items()}
    with np.load(parent/(tag+'.npz'),allow_pickle=False) as hist:
        check(np.array_equal(names,hist['names']) and np.array_equal(ids,hist['idx']) and
              np.array_equal(arr['y'],hist['y']) and np.array_equal(groups[ids],hist['group']),'Row drift')
    check(pos==len(ids) and all(np.isfinite(v).all() for v in arr.values()),'Evaluation failure')
    return atomic_npz(root/(tag+'.npz'),names=np.array(names),idx=np.array(ids),group=groups[ids],**arr)


def setup(paths):
    from fate_oia.engine.ci26_base import digest_state,file_sha256,make_base,object_sha256,seed_all
    from fate_oia.engine.train_ci26 import source_id,shuffled
    from fate_oia.engine.ci27_data import data,load_plan,split_indices
    parent=Path('../ci28_joint01')
    pm,pe=[read(parent/k) for k in ('manifest.json','COMPLETE.json')]
    am=read(Path('../ci28_adapt03/manifest.json'))
    check(pm['identity']==am['pilot']==pe['identity'] and not pe['test'] and pe['steps']==1556 and
          all(file_sha256(parent/(k+'.npz'))==v for k,v in pe['files'].items()),'Incomplete parent')
    hashes={k:file_sha256(v) for k,v in paths.items()}
    check(hashes==dict(am['modules'],adapt=am['script']) and pm['source']==am['source']==source_id(),
          'Base implementation changed')
    full,d,ex,st,joint,adapt=[module(paths[k],k) for k in ('full','addon','exchange','saturation','joint','adapt')]
    ref=ex.load_source(paths['source'])
    cfg,opt,ds,_=data()
    scan=Path('../ci27_scan01/data.json')
    g,split=load_plan(scan,ds)
    groups=np.unique(g,return_inverse=True)[1].reshape(-1)
    fit,cal,outer=split_indices(g,split,4)
    fit=sorted(set(fit)-set(cal))
    outer=shuffled(outer,23275)
    check([len(fit),len(cal),len(outer)]==[11646,1312,3124] and pm['scan']==file_sha256(scan) and
          [object_sha256(i) for i in (fit,cal,outer)]==pm['split'],'Training roster')
    ys=np.asarray([ds.samples[i].action+ds.samples[i].reason for i in fit],np.float32)
    prior=((ys.sum(0)+1)/(len(ys)+2)).tolist()
    counts=(np.bincount((ys[:,:4]@2**np.arange(4)).astype(int),minlength=16)+1).tolist()
    cfg['data']['prefetch_factor']=2
    seed_all(SEED)
    dino=make_base(cfg,opt).foundation.dino.eval().requires_grad_(False)
    check(digest_state(dino.state_dict())==pe['backbone']==am['public'],'Backbone')
    seed_all(SEED)
    base=adapt.build(full,d,ex,ref,st,dino.backbone,prior,counts)
    full.check_binding({'contrast':base['net']},st)
    check(digest_state(base['tail'].state_dict())==pm['initial'],'Tail initialization')
    spec=dict(script=file_sha256(Path(__file__)),modules=hashes,source=pm['source'],scan=pm['scan'],split=pm['split'],
            parent=pm['identity'],backbone=pe['backbone'],initial=digest_state(base.state_dict()),
            design=DESIGN,batch=30,seed=SEED,steps=STEPS,epochs=4,fit=len(fit),cal=len(cal),outer=len(outer),
            test=False,feature_cache=False,prior=prior,counts=counts,trainable=sum(q.numel() for q in base.parameters()),
            cuda_deterministic=torch.are_deterministic_algorithms_enabled(),torch_version=str(torch.__version__))
    manifest=dict(identity=object_sha256(spec),**spec)
    return manifest,(full,d,ex,ref,st,joint,adapt),cfg,opt,ds,dino,groups,fit,cal,outer,base,parent


def trainer(root,resume,paths):
    from fate_oia.engine.ci26_base import OrderedImages,atomic,digest_state,file_sha256,load,log,object_sha256,truth
    from fate_oia.engine.train_ci26 import shuffled,check_batch_names,verify_space
    torch.use_deterministic_algorithms(True,warn_only=True)
    m,mods,cfg,opt,ds,dino,groups,fit,cal,outer,base,parent=setup(paths)
    full,d,ex,ref,st,joint,adapt=mods
    models=nn.ModuleDict({'base':base})
    optim={'base':adapt.optimizer_for(base)}
    averages=nn.ModuleDict()
    totals={k:torch.zeros(7,4,device='cuda',dtype=torch.double) for k in ARMS}
    ckfile=root/'last.pth'
    reference=[json.loads(v)['order'] for v in (parent/'events.jsonl').read_bytes().splitlines() if b'"event":"coverage"' in v]
    check(len(reference)==4,'Missing shared sequence')
    def branch():
        for k in ARMS[1:]:
            model=models[k]=copy.deepcopy(base)
            optim[k]=adapt.optimizer_for(model)
            optim[k].load_state_dict(copy.deepcopy(optim['base'].state_dict()))
        for k,model in models.items():
            full.check_binding({'contrast':model['net']},st)
            averages[k]=copy.deepcopy(model).eval().requires_grad_(False)
        check(len({p.data_ptr() for model in models.values() for p in model.parameters()})==
              len(ARMS)*len(list(base.parameters())),'Shared optimizer target')
    def checkpoint(t):
        free=verify_space(root,opt)
        need=m['trainable']*16*len(models)/2**20
        check(free>need+400,'Insufficient space for atomic journal')
        atomic(ckfile,dict(identity=m['identity'],step=t,model=models.state_dict(),swa=averages.state_dict(),
               optim={k:o.state_dict() for k,o in optim.items()},totals=totals))
    start=0
    if resume:
        check(m==read(root/'manifest.json') and not (root/'COMPLETE.json').exists(),'Identity changed')
        if ckfile.exists():
            ck=load(ckfile)
            start=ck['step']
            check(ck['identity']==m['identity'] and 0<start<=4*STEPS,'Bad journal')
            if start>=STEPS:
                branch()
            models.load_state_dict(ck['model'])
            averages.load_state_dict(ck['swa'])
            for k,o in optim.items():
                o.load_state_dict(ck['optim'][k])
            for k in ARMS:
                totals[k].copy_(ck['totals'][k])
            del ck
            log(root,'resume',step=start)
    else:
        atomic(root/'manifest.json',m)
        log(root,'init',identity=m['identity'],free=verify_space(root,opt),params=m['trainable'])
    loader=OrderedImages(ds,cfg,30,4,SEED)
    for ep in range(start//STEPS,4):
        order=shuffled(fit,SEED+ep+1)
        check(object_sha256(order)==reference[ep],'Input order')
        names=[ds.samples[i].file_name for i in order]
        pos=max(0,(start-ep*STEPS)*30)
        for j,batch in enumerate(loader.order(order[pos:]),pos//30):
            t=ep*STEPS+j+1
            n=check_batch_names([batch],names,pos)
            y=truth(batch).cuda()
            g=torch.as_tensor(groups[order[pos:pos+n]],device='cuda')
            cache=joint.prefix(dino.backbone,batch['image'].cuda(non_blocking=True))
            audit=j==0
            report=audit or j%60==0 or pos+n==len(order)
            diag,paths={},{}
            for key,model in models.items():
                v,mass,signals=update(mods,key,dino.backbone,model,optim[key],cache,y,g,t,audit)
                totals[key].add_(mass)
                if report:
                    diag[key]=v.tolist()
                if audit:
                    paths[key]=signals
            pos+=n
            del cache
            if report:
                log(root,'update',step=t,epoch=ep+1,n=pos,rates=joint.schedule(t),diag=diag,paths=paths,
                    peak_mib=torch.cuda.max_memory_reserved()//2**20)
            if pos==len(fit):
                if ep==0:
                    branch()
                for key,model in models.items():
                    full.blend(averages[key],model,ep+1)
                heads={k:digest_state(v['net'].state_dict()) for k,v in models.items()}
                tails={k:digest_state(v['tail'].state_dict()) for k,v in models.items()}
                check((len(set(tails.values()))==1)==(ep==0) and
                      (len(set(heads.values()))==1)==(ep==0),'No treatment separation')
                log(root,'coverage',step=t,epoch=ep+1,n=pos,order=reference[ep],heads=heads,tails=tails,
                    totals={k:v.tolist() for k,v in totals.items()})
            if t in (1,STEPS+1) or j==199 or pos==len(fit):
                checkpoint(t)
        check(pos==len(fit),'Partial epoch')
    weights=digest_state(averages.state_dict())
    ck=load(ckfile)
    check(ck['identity']==m['identity'] and ck['step']==4*STEPS and digest_state(ck['swa'])==weights and
          digest_state(ck['model'])==digest_state(models.state_dict()) and
          all(torch.equal(ck['totals'][k],v.cpu()) for k,v in totals.items()),'Checkpoint replay mismatch')
    averages.load_state_dict(ck['swa'])
    del ck
    for model in averages.values():
        full.check_binding({'contrast':model['net']},st)
    seen=shuffled(fit,SEED+101)[:len(cal)]
    files={tag:evaluate(root,tag,mods,dino.backbone,averages,loader,ds,ids,groups,parent)
           for tag,ids in [('cal',cal),('seen',seen),('outer',outer)]}
    check(digest_state(averages.state_dict())==weights and digest_state(dino.state_dict())==m['backbone'],
          'Evaluation changed weights')
    atomic(root/'COMPLETE.json',dict(identity=m['identity'],test=False,steps=4*STEPS,n=len(outer),files=files,
           checkpoint=file_sha256(ckfile),weights=weights,totals={k:v.tolist() for k,v in totals.items()}))
    log(root,'complete',steps=4*STEPS,n=len(outer),weights=weights)


if __name__=='__main__':
    import msvcrt
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    parser=argparse.ArgumentParser()
    for key in ('root','source','exchange','addon','joint','saturation','full','adapt'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--resume',action='store_true')
    args=vars(parser.parse_args())
    root,resume=args.pop('root'),args.pop('resume')
    root.mkdir(exist_ok=resume)
    with (root/'lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            trainer(root,resume,args)
        except Exception as exc:
            from fate_oia.engine.ci26_base import log
            log(root,'failed',error=type(exc).__name__,message=str(exc)[:550])
            raise
