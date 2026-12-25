"""Matched 2x2 stop-gradient experiment on the exact CI28 one-way reader."""
import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def module(src, name):
    spec=importlib.util.spec_from_file_location(name,src)
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


ARMS={'joint':(False,False),'local_stop':(False,True),'field_stop':(True,False),'both_stop':(True,True)}


def build(ex,ex_path,prior,freq,signs):
    # Loading a separate module keeps all upstream equations and weights byte-for-byte intact.
    stopped=module(ex_path,'detached_exchange')
    stopped.centered=lambda z,p: ex.centered(z.detach(),p)
    reference=ex.branches(prior,freq,signs)['one']
    net=nn.ModuleDict()
    for name,(global_stop,local_stop) in ARMS.items():
        field=(stopped if global_stop else ex).Field(prior,freq,signs)
        read=(stopped if local_stop else ex).Exchange(field)
        net[name]=nn.ModuleDict(dict(field=field,reader=read))
        net[name].load_state_dict(reference.state_dict())
    return net


def check_paths(ex,model,raw,y):
    result={}
    previous=None
    for name,net in model.items():
        g,x,_,_,_,_,_,parts,final,_,_=ex.plan(net,raw,raw.mean(2),0.)
        if previous is None:
            previous=(g['z'].detach(),final['z'].detach())
        need(torch.equal(previous[0],g['z']) and torch.equal(previous[1],final['z']),'Initial forward drift')
        norms=[]
        for out,part,weight in [(g,net['field'],net['field'].readout),(final,net['reader'],net['reader'].weight)]:
            k=(y[:,:4].long()*(1<<torch.arange(4,device=raw.device))).sum(1)
            act=nn.functional.cross_entropy(out['energy'],k)
            ag,fg=torch.autograd.grad(act,[weight,part.factor],retain_graph=True)
            rg=torch.autograd.grad(ex.risk(out,y,part.prior).mean()-act,weight)[0]
            aa,rr=ag[4:25],rg[4:25]
            norms.append([float(aa.norm()),float(rr.norm()),float(fg.norm())])
        need(all((v[0]==0.)==expected and v[1]>0 and v[2]>0 for v,expected in zip(norms,ARMS[name])),
             'Unexpected gradient path')
        result[name]=norms
    return result


@torch.no_grad()
def view(ex,model,raw):
    z={}
    for name,net in model.items():
        g,x,_,_,first,_,_,parts,out,_,_=ex.plan(net,raw,raw.mean(2),0.)
        z[name]=out['z']
        z[name+'_g']=g['z']
        z[name+'_first']=first['z']
        a=net['reader']
        z[name+'_no_local_factor']=a.update(x,a.combine(parts)[0],'direct')['z']
    return z


@torch.no_grad()
def predict(root,tag,model,ex,ref,dino,loader,ds,ids,groups,reader):
    from fate_oia.engine.ci26_base import truth,log
    from fate_oia.engine.ci27_replay import atomic_npz
    from fate_oia.engine.train_ci26 import check_batch_names
    names=[ds.samples[i].file_name for i in ids]
    pos,rows=0,{}
    model.eval()
    for batch in loader.order(ids):
        n=check_batch_names([batch],names,pos)
        raw=ref.encode(dino,batch).float()
        outputs=reader(ex,model,raw)
        outputs['y']=truth(batch).bool()
        for k,v in outputs.items():
            rows.setdefault(k,[]).append(v.cpu().numpy())
        pos+=n
        if pos%900==0 or pos==len(ids):
            log(root,'eval',n=pos,tag=tag)
    values={k:np.concatenate(v) for k,v in rows.items()}
    need(pos==len(ids) and all(np.isfinite(v).all() for v in values.values()),'Evaluation')
    return atomic_npz(root/(tag+'.npz'),idx=np.array(ids),group=groups[ids],names=np.array(names),**values)


def run(root,source,exchange,resume,addon=None):
    from fate_oia.engine.ci26_base import (OrderedImages,atomic,digest_state,file_sha256,load,log,make_base,
        object_sha256,seed_all,truth)
    from fate_oia.engine.ci27_data import data,load_plan,split_indices
    from fate_oia.engine.train_ci26 import source_id,shuffled,check_batch_names,verify_space
    parent=Path('../ci28_exchange01')
    m=json.loads((parent/'manifest.json').read_bytes())
    end=json.loads((parent/'COMPLETE.json').read_bytes())
    events=[json.loads(k) for k in (parent/'events.jsonl').read_bytes().splitlines()]
    scan=Path('../ci27_scan01/data.json')
    need(m['source']==source_id() and m['identity']==end['identity'] and not end['smoke'] and not end['test']
         and file_sha256(exchange)==m['script'] and file_sha256(source)==m['ref'] and file_sha256(scan)==m['scan']
         and file_sha256(parent/'last.pth')==end['checkpoint'] and end['steps']==1556,'Invalid parent')
    ex=module(exchange,'ex_training')
    ref=ex.load_source(source)
    variant=module(addon,'variant') if addon else None
    cfg,opt,ds,_=data()
    g,split=load_plan(scan,ds)
    groups=np.unique(g,return_inverse=True)[1].reshape(-1)
    fit,cal,outer=split_indices(g,split,4)
    fit=sorted(set(fit)-set(cal))
    outer=shuffled(outer,23275)
    need([object_sha256(v) for v in (fit,cal,outer)]==m['split'],'Changed membership')
    seed,batch,steps,epochs=[m[k] for k in ('seed','batch','steps','epochs')]
    info={k:m[k] for k in ('source','scan','ref','test','feature_cache','seed','batch','steps','epochs','fit',
                         'cal','held','lr','warm','wd','split','budget','views','selection')}
    info.update(script=file_sha256(Path(__file__)),exchange=m['script'],parent=m['identity'],
                addon=file_sha256(addon) if addon else None,design=variant.DESIGN if variant else ARMS)
    key=object_sha256(info)
    path=root/'last.pth'
    if resume:
        need(json.loads((root/'manifest.json').read_bytes())['identity']==key and not (root/'COMPLETE.json').exists(),'Resume')
    else:
        atomic(root/'manifest.json',dict(identity=key,**info))
    verify_space(root,opt)
    seed_all(seed)
    dino=make_base(cfg,opt).foundation.dino.eval().requires_grad_(False)
    need(digest_state(dino.state_dict())==end['backbone'],'Backbone')
    seed_all(seed)
    freq=np.asarray(m['counts'])
    factory=variant.build if variant else build
    model=factory(ex,exchange,torch.tensor(m['priors']),torch.tensor(freq/freq.sum(),dtype=torch.float32),
                  ref.polarities()).cuda()
    initial=[digest_state(v.state_dict()) for v in model.values()]
    if not variant:
        need(len(set(initial))==1 and initial[0]==events[0]['weights'][0],'Initialization')
    log(root,'init',identity=key,backbone=end['backbone'],weights=initial,arms=list(model.keys()),
        params=[sum(v.numel() for v in arm.parameters()) for arm in model.values()])
    optm=torch.optim.AdamW(model.parameters(),lr=m['lr'],weight_decay=m['wd'])
    start=0
    if resume:
        ck=load(path)
        need(ck['identity']==key and ck['backbone']==end['backbone'],'Resume checkpoint')
        model.load_state_dict(ck['model'])
        optm.load_state_dict(ck['optimizer'])
        start=ck['step']
        log(root,'resumed',step=start)
    loader=OrderedImages(ds,cfg,batch,4,seed)
    for ep in range(start//steps,epochs):
        model.train()
        order=shuffled(fit,seed+ep+1)
        names=[ds.samples[i].file_name for i in order]
        pos=max(0,(start-ep*steps)*batch)
        for j,b in enumerate(loader.order(order[pos:]),pos//batch):
            t=ep*steps+j+1
            n=check_batch_names([b],names,pos)
            group_id=torch.as_tensor(groups[order[pos:pos+n]],device='cuda')
            y=truth(b).cuda()
            raw=ref.encode(dino,b).float()
            means=raw.mean(2)
            rng=torch.Generator(device='cuda').manual_seed(seed+99000+t)
            noise=-torch.empty(n,144,device='cuda').exponential_(generator=rng).log()
            r=t/(steps*epochs)
            phase=max(0.,r-m['warm'])/(1.-m['warm'])
            lr=m['lr']*min(1.,r/m['warm'])*(.55+.45*math.cos(math.pi*phase))
            optm.param_groups[0]['lr']=lr
            optm.zero_grad(set_to_none=True)
            if t==1:
                test=variant.check_paths if variant else check_paths
                log(root,'paths',equal=True,checks=test(ex,model,raw,y))
            with torch.no_grad():
                donor=ref.nearest(next(iter(model.values()))['field'](raw)['z'].sigmoid(),group_id)
            diag=[]
            for name,net in model.items():
                if variant:
                    loss,stat=variant.train(ex,name,net,raw,means,y,donor,noise,ep,j==0)
                else:
                    loss,stat=ex.train_arm(net,raw,means,y,donor,noise,0.,False,j==0)
                loss.backward()
                buckets=variant.buckets(net) if variant else [p.parameters() for p in net.values()]
                norms=[torch.nn.utils.clip_grad_norm_(p,1.,error_if_nonfinite=True) for p in buckets]
                diag.append(torch.cat((stat,torch.stack(norms))))
            optm.step()
            pos+=n
            if j%90==0 or pos==len(order):
                log(root,'update',step=t,epoch=ep+1,n=pos,lr=lr,diag=torch.stack(diag).tolist(),
                    peak_mib=torch.cuda.max_memory_reserved()//2**20)
            if t==1 or t%100==0 or pos==len(order):
                verify_space(root,opt)
                atomic(path,dict(identity=key,step=t,backbone=end['backbone'],model=model.state_dict(),optimizer=optm.state_dict()))
        hashes=[digest_state(net.state_dict()) for net in model.values()]
        fields=[digest_state(net['field'].state_dict()) for net in model.values()]
        old=next(v for v in events if v['event']=='coverage' and v['epoch']==ep+1)
        need(pos==len(order) and old['order']==object_sha256(order),'Image coverage')
        if not variant:
            need(fields[0]==fields[1] and fields[2]==fields[3] and fields[0]!=fields[2],'Field coupling')
        log(root,'coverage',n=pos,epoch=ep+1,order=old['order'],weights=hashes,fields=fields,original=old['weights'][0])
    ck=load(path)
    final=digest_state(model.state_dict())
    need(ck['step']==1556 and ck['identity']==key and digest_state(ck['model'])==final,'Checkpoint')
    model.load_state_dict(ck['model'])
    reader=variant.view if variant else view
    files={tag:predict(root,tag,model,ex,ref,dino,loader,ds,ids,groups,reader) for tag,ids in [('cal',cal),('outer',outer)]}
    need(digest_state(model.state_dict())==final and digest_state(dino.state_dict())==end['backbone'],'State')
    atomic(root/'COMPLETE.json',dict(identity=key,files=files,test=False,steps=1556,checkpoint=file_sha256(path),
                                    weights=final,backbone=end['backbone']))
    log(root,'complete',n=len(outer),steps=1556,weights=final)


if __name__=='__main__':
    import msvcrt
    parser=argparse.ArgumentParser()
    for k in ('root','source','exchange','addon'):
        parser.add_argument('--'+k,type=Path,required=k!='addon')
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    args.root.mkdir(exist_ok=args.resume)
    with (args.root/'lock').open('a+b') as fp:
        fp.seek(0)
        msvcrt.locking(fp.fileno(),msvcrt.LK_NBLCK,1)
        run(**vars(args))
