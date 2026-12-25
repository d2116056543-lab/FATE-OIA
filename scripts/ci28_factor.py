"""Matched 2x2 screen: action donor penalty and isolated action supervision, not new data."""
import argparse
import copy
from contextlib import nullcontext
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


SEED,STEPS=282113,389
ARMS=('original','release','independent','both')
DESIGN=dict(reject_removed=['release','both'],own_aux=['independent','both'],own_weight=.5,
            ranking=.20,budget=192,warmup=1,epochs=4,shared='first read and address set, equal reason branch',
            scope='Existing joint 16-state prediction for all arms. Auxiliary term is training only.')


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def module(path,tag):
    spec=importlib.util.spec_from_file_location(tag,path)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def read(p):
    return json.loads(p.read_bytes())


def build(f,d,ex,ref,exchange,spec,backbone,paired_math=False):
    head,models,_=f.build(d,ex,ref,exchange,spec,backbone)
    prototype=models['dispute']
    names=(*ARMS,'twin') if paired_math else ARMS
    nets=nn.ModuleDict({k:copy.deepcopy(prototype) for k in names})
    groups=[list(head.parameters())]+[sum((f.buckets(net)[i] for net in nets.values()),[]) for i in (0,1)]
    ids=[id(p) for params in groups for p in params]
    require(len(ids)==len(set(ids))==len(list(head.parameters()))+len(list(nets.parameters())),'Incomplete optimizer')
    opt=torch.optim.AdamW([dict(params=p) for p in groups],weight_decay=.03)
    return head,nets,opt


def kernel(math_only):
    if not math_only or not torch.cuda.is_available():
        return nullcontext()
    if hasattr(torch.nn,'attention') and hasattr(torch.nn.attention,'sdpa_kernel'):
        att=torch.nn.attention
        return att.sdpa_kernel([att.SDPBackend.MATH])
    return torch.backends.cuda.sdp_kernel(enable_flash=False,enable_math=True,enable_mem_efficient=False)


def repeat_backward(net,inputs):
    # Identical input and upstream gradient, no optimizer step, no change to training RNG.
    coarse,fine,low=inputs
    x=torch.cat((coarse,fine+net.r.skip(low)),1).detach()
    block=net.r.block
    require(not block.training and getattr(block.attn,'ci26_fast',False),'Expected SDPA in copied block')
    result={}
    for tag,m in [('default',False),('math',True)]:
        with kernel(m),torch.autocast('cuda',dtype=torch.bfloat16):
            y=block(x)
        grad=torch.linspace(-1.,1.,y.numel(),device=x.device).reshape_as(y).to(y.dtype)
        copies=[torch.autograd.grad(y,block.attn.qkv.weight,grad,retain_graph=True)[0] for _ in range(4)]
        require(all(torch.isfinite(v).all() and v.norm()>0 for v in copies),'Invalid SDPA probe')
        result[tag]=[int(torch.count_nonzero(v!=copies[0])) for v in copies[1:]]
        result[tag+'_max']=max(float((v-copies[0]).abs().max()) for v in copies[1:])
    require(not any(result['math']),'Math backward is not repeatable')
    return result


def own_loss(initial,increment,y):
    z=initial.detach()+increment
    per_class=F.binary_cross_entropy_with_logits(z,y,reduction='none').mean(0)
    pairs=(y[:,None]>y[None,:]).float()
    rank=(pairs*F.softplus(z[None,:]-z[:,None])).sum((0,1))/pairs.sum((0,1)).clamp_min(1)
    return per_class+.2*rank


def terms(f,d,ex,net,head,prop,clean,wrong,y,group,block,name):
    a,r,_=f.objective(d,ex,net,head,prop,clean,wrong,y,group,block)
    prior=prop['z'][:,:4]
    bad=wrong['z'][:,:4]-prior
    own=clean['vis']+clean['bridge']
    penalty=.1*(F.relu(bad.abs()-.15*(clean['z'][:,:4]-prior).detach().abs()).square()+.04*bad.square()).mean()
    extra=.5*own_loss(prior,own,y[:,:4]).mean()
    # Same rejection expression as the published control. Remove only its action term.
    if name in DESIGN['reject_removed']:
        a=a-penalty
    if name in DESIGN['own_aux']:
        a=a+extra
    return a,r,penalty,extra


def step(f,d,ex,ref,head,nets,opt,dino,batch,y,group,t,audit):
    for pg,lr in zip(opt.param_groups,f.schedule(t)):
        pg['lr']=lr
    opt.zero_grad(set_to_none=True)
    backbone=dino.backbone
    raw,h=f.encode(ref,dino,batch)
    pred=head(raw)
    main=d.losses(pred,y,head.prior)[0].mean()+.20*ex.ranking(pred['z'],y)
    main.backward()
    diag={'base':torch.cat((main.detach().view(1),f.clip(head)))}
    audit_rows={}
    if t>STEPS:
        prop=f.propose(d,head,raw)
        if audit:
            require(torch.equal(pred['z'],prop['z']),'First read changed')
            before=[p.grad.clone() for p in head.parameters()]
        mask=f.hidden_slots(len(raw),raw.device,t)
        ids=f.choose(f.propose(d,head,raw,mask))['dispute']
        donor=f.donors(prop,group)
        good,foreign=f.gather(raw,h,ids),f.gather(raw,h,ids,donor)
        labels=(y[:,:4].long()*(1<<torch.arange(4,device=y.device))).sum(1)
        if 'twin' in nets and audit and y.is_cuda:
            audit_rows['repeat_backward']=repeat_backward(nets['original'],good)
        for name,net in nets.items():
            with kernel('twin' in nets):
                clean=net(d,prop,good,backbone.norm)
                wrong=net(d,prop,foreign,backbone.norm)
            if t==STEPS+1:
                require(torch.equal(clean['z'],prop['z']),'Initial correction')
            a,r,pen,extra=terms(f,d,ex,net,head,prop,clean,wrong,y,group,backbone.blocks[10],name)
            if audit:
                task=(F.cross_entropy(clean['energy'],labels),d.losses(clean,y,head.prior)[1][:,4:].mean())
                paths=f.check_links(head,net,a,r,t==STEPS+1,task)
                testgrad=torch.autograd.grad(a,wrong['z'],retain_graph=True)[0][:,:4]
                require(not testgrad.any() if name in DESIGN['reject_removed'] else (t==STEPS+1 or testgrad.norm()>0),
                        'Wrong foreign action gradient')
                grads=[torch.autograd.grad(obj,net.a.out,retain_graph=True)[0].norm() for obj in (a,pen,extra)]
                audit_rows[name]=dict(path=paths,action_reject_own=torch.stack(grads).tolist())
            (a+r).backward()
            diag[name]=torch.cat((torch.stack((a.detach(),r.detach(),pen.detach(),extra.detach())),f.clip(net),
                                  clean['vis'].detach().abs().mean(0),clean['gate'].detach().mean(0)))
        if audit:
            require(all(torch.equal(g,p.grad) for g,p in zip(before,head.parameters())),'First read polluted')
            require(not any(p.grad is not None for p in backbone.parameters()),'Unfrozen prefix')
    opt.step()
    if 'twin' in nets and t>STEPS:
        require(torch.equal(diag['original'],diag['twin']),'Same-treatment control diverged at '+str(t))
        require(all(torch.equal(diag['original'][1],diag[k][1]) for k in ARMS),'Reason loss drift at '+str(t))
    return diag,audit_rows


@torch.no_grad()
def views(f,d,head,nets,raw,h,norm,group,detail):
    prop=f.propose(d,head,raw)
    ids=f.choose(prop)['dispute']
    inputs=f.gather(raw,h,ids)
    out=dict(base=prop['z'])
    if detail:
        foreign=f.gather(raw,h,ids,f.donors(prop,group))
    for name,net in nets.items():
        clean=net(d,prop,inputs,norm)
        out[name]=clean['z'][:,:4]
        if name=='original':
            out['reasons']=clean['z'][:,4:]
        else:
            require(torch.equal(out['reasons'],clean['z'][:,4:]),'Different explanations across arms')
        if detail:
            out[name+'_cut']=net(d,prop,inputs,norm,private=False)['z'][:,:4]
            out[name+'_donor']=net(d,prop,foreign,norm)['z'][:,:4]
            for key in ('vis','bridge','gate'):
                out[name+'_'+key]=clean[key]
    return out,ids


@torch.no_grad()
def evaluate(root,tag,f,d,ref,head,nets,dino,loader,ds,ids,groups,parent):
    from fate_oia.engine.ci26_base import log,truth
    from fate_oia.engine.train_ci26 import check_batch_names
    from fate_oia.engine.ci27_replay import atomic_npz
    names=[ds.samples[i].file_name for i in ids]
    pos,rows=0,{}
    head.eval()
    nets.eval()
    with np.load(parent/(tag+'.npz'),allow_pickle=False) as old:
        require(np.array_equal(old['names'],names),'Archive order')
        chosen=old['chosen'] if tag=='outer' else None
        for b in loader.order(ids):
            n=check_batch_names([b],names,pos)
            raw,h=f.encode(ref,dino,b)
            group=torch.as_tensor(groups[ids[pos:pos+n]],device=raw.device)
            with kernel('twin' in nets):
                out,index=views(f,d,head,nets,raw,h,dino.backbone.norm,group,tag=='outer')
            if chosen is not None:
                require(np.array_equal(index.cpu().numpy(),chosen[pos:pos+n]),'Address drift')
            out['y']=truth(b).bool()
            for k,v in out.items():
                rows.setdefault(k,[]).append(v.cpu().numpy())
            pos+=n
            if pos%900==0 or pos==len(ids):
                log(root,'eval',tag=tag,n=pos)
        arr={k:np.concatenate(v) for k,v in rows.items()}
        historical=np.array_equal(old['dispute'],np.c_[arr['original'],arr['reasons']])
        require(pos==len(ids) and all(np.isfinite(v).all() for v in arr.values()) and
                all(np.array_equal(old[k],arr[k]) for k in ('base','y')),'Historical first read or labels')
        if 'twin' in nets:
            require(all(np.array_equal(arr[k],arr[k.replace('original','twin')]) for k in arr
                        if k.startswith('original')),'Twin prediction mismatch')
        else:
            require(historical,'Historical fork replay')
    log(root,'paired',tag=tag,n=pos,exact=True,addresses=chosen is not None,historical_second=historical,
        reference='math_twin' if 'twin' in nets else 'dispute')
    return atomic_npz(root/(tag+'.npz'),idx=np.array(ids),names=np.array(names),group=groups[ids],**arr)


def trainer(root,source,exchange,addon,fork,resume,paired_math=False):
    from fate_oia.engine.ci26_base import (OrderedImages,atomic,digest_state,file_sha256,load,log,
                                         make_base,object_sha256,seed_all,truth)
    from fate_oia.engine.ci27_data import data,load_plan,split_indices
    from fate_oia.engine.train_ci26 import source_id,shuffled,check_batch_names,verify_space
    parent=Path('../ci28_fork01')
    m,end=[read(parent/k) for k in ('manifest.json','COMPLETE.json')]
    spec=read(Path('../ci28_exchange01/manifest.json'))
    scan=Path('../ci27_scan01/data.json')
    require(m['identity']==end['identity'] and not m['test'] and not end['test'] and end['steps']==4*STEPS and
            m['script']==file_sha256(fork) and m['source']==source_id() and m['scan']==file_sha256(scan) and
            m['ref']==file_sha256(source) and m['exchange']==file_sha256(exchange) and m['addon']==file_sha256(addon)
            and all(file_sha256(parent/(k+'.npz'))==v for k,v in end['files'].items()),'Unpaired control')
    f,d,ex=[module(path,tag) for path,tag in ((fork,'fork'),(addon,'demand'),(exchange,'exchange'))]
    ref=ex.load_source(source)
    cfg,opt,ds,_=data()
    g,split=load_plan(scan,ds)
    groups=np.unique(g,return_inverse=True)[1].reshape(-1)
    fit,cal,outer=split_indices(g,split,4)
    fit=sorted(set(fit)-set(cal))
    outer=shuffled(outer,23275)
    require([len(fit),len(cal),len(outer)]==[11646,1312,3124] and
            [object_sha256(x) for x in (fit,cal,outer)]==m['split'],'Membership')
    seed_all(SEED)
    dino=make_base(cfg,opt).foundation.dino.eval().requires_grad_(False)
    seed_all(SEED)
    head,nets,optim=build(f,d,ex,ref,exchange,spec,dino.backbone,paired_math)
    require(digest_state(dino.state_dict())==m['backbone']==end['backbone'] and
            digest_state(head.state_dict())==m['head_start'] and
            all(digest_state(h.state_dict())==m['initial'][0] for h in nets.values()),'Initialization')
    info=dict(script=file_sha256(Path(__file__)),source=m['source'],scan=m['scan'],parent=m['identity'],fork=m['script'],
              split=m['split'],backbone=m['backbone'],test=False,feature_cache=False,fit=len(fit),cal=len(cal),
              outer=len(outer),batch=30,seed=SEED,steps=STEPS,arms=list(nets),design=DESIGN,
              control='math_twin' if paired_math else 'historical_dispute')
    manifest=dict(identity=object_sha256(info),**info)
    path=root/'last.pth'
    verify_space(root,opt)
    start=0
    if resume:
        require(read(root/'manifest.json')==manifest and not (root/'COMPLETE.json').exists(),'Resume protocol')
        if path.exists():
            ck=load(path)
            require(ck['identity']==manifest['identity'] and 0<ck['step']<=4*STEPS,'Bad checkpoint')
            head.load_state_dict(ck['head'])
            nets.load_state_dict(ck['nets'])
            optim.load_state_dict(ck['optimizer'])
            start=ck['step']
            del ck
            log(root,'resume',step=start)
    else:
        atomic(root/'manifest.json',manifest)
        log(root,'init',identity=manifest['identity'])
    ref_rows={v['epoch']:v for v in map(json.loads,(parent/'events.jsonl').read_bytes().splitlines()) if v['event']=='coverage'}
    loader=OrderedImages(ds,cfg,30,4,SEED)
    for ep in range(start//STEPS,4):
        order=shuffled(fit,SEED+ep+1)
        names=[ds.samples[i].file_name for i in order]
        pos=max(0,(start-ep*STEPS)*30)
        head.train()
        nets.eval()
        for j,batch in enumerate(loader.order(order[pos:]),pos//30):
            n=check_batch_names([batch],names,pos)
            t=ep*STEPS+j+1
            group=torch.as_tensor(groups[order[pos:pos+n]],device='cuda')
            audit=j==0 or t==STEPS+2
            diag,paths=step(f,d,ex,ref,head,nets,optim,dino,batch,truth(batch).cuda(),group,t,audit)
            pos+=n
            if j%60==0 or pos==len(fit) or audit:
                log(root,'update',epoch=ep+1,n=pos,step=t,paths=paths,lr=f.schedule(t),
                    diag={k:v.tolist() for k,v in diag.items()},peak_mib=torch.cuda.max_memory_reserved()//2**20)
            if pos==len(fit):
                q=ref_rows[ep+1]
                hashes={k:digest_state(net.state_dict()) for k,net in nets.items()}
                reasons={digest_state(net.r.state_dict()) for net in nets.values()}
                require(digest_state(head.state_dict())==q['head'] and object_sha256(order)==q['order'],'Head or order drift')
                require(hashes['original']==(hashes['twin'] if paired_math else q['branches']['dispute']),'Control drift')
                require(len(reasons)==1,'Explanation weights diverged')
                require(len(set(hashes.values()))==(1 if ep==0 else 4),'Unexpected number of active arms')
                log(root,'coverage',epoch=ep+1,n=pos,step=t,order=q['order'],head=q['head'],branches=hashes,reason=reasons.pop())
            if t in (1,STEPS+1) or j%100==99 or pos==len(fit):
                verify_space(root,opt)
                atomic(path,dict(identity=manifest['identity'],step=t,head=head.state_dict(),nets=nets.state_dict(),
                                 optimizer=optim.state_dict()))
        require(pos==len(fit),'Incomplete epoch')
    weights=digest_state([head.state_dict(),nets.state_dict()])
    ck=load(path)
    require(ck['identity']==manifest['identity'] and ck['step']==4*STEPS and digest_state([ck['head'],ck['nets']])==weights,
            'Final checkpoint')
    head.load_state_dict(ck['head'])
    nets.load_state_dict(ck['nets'])
    del ck
    files={tag:evaluate(root,tag,f,d,ref,head,nets,dino,loader,ds,ids,groups,parent)
           for tag,ids in [('cal',cal),('seen',shuffled(fit,SEED+101)[:len(cal)]),('outer',outer)]}
    require(digest_state([head.state_dict(),nets.state_dict()])==weights and digest_state(dino.state_dict())==m['backbone'],
            'Evaluation changed model')
    atomic(root/'COMPLETE.json',dict(identity=manifest['identity'],files=files,weights=weights,test=False,n=len(outer),
                                    steps=4*STEPS,checkpoint=file_sha256(path)))
    log(root,'complete',n=len(outer),steps=4*STEPS,weights=weights)


if __name__=='__main__':
    import msvcrt
    parser=argparse.ArgumentParser()
    for key in ('root','source','exchange','addon','fork'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--paired-math',action='store_true')
    args=parser.parse_args()
    args.root.mkdir(exist_ok=args.resume)
    with (args.root/'lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            trainer(**vars(args))
        except Exception as exc:
            from fate_oia.engine.ci26_base import log
            log(args.root,'failed',error=type(exc).__name__,message=str(exc)[:500])
            raise
