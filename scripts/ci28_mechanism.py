"""Reproduce the calibration set outputs before measuring credit, attention, and stage mass."""
import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


def need(ok,msg):
    if not ok:
        raise ValueError(msg)


def grad_stats(ex,net,raw,y):
    f=net['field']
    tensors=[]
    centered=ex.centered
    def tap(z,prior):
        tensors.append(z)
        return centered(z,prior)
    ex.centered=tap
    try:
        g=f(raw)
    finally:
        ex.centered=centered
    need(len(tensors)==1 and torch.equal(tensors[0],g['z'][:,4:]),'Wrong tap')
    z=tensors[0]
    joint=g['energy']
    idx=(y[:,:4].long()*(1<<torch.arange(4,device=y.device))).sum(1)
    a=F.cross_entropy(joint,idx,reduction='none')
    w=((1-f.prior[4:])/f.prior[4:]).sqrt().clamp(1,5)
    r=F.binary_cross_entropy_with_logits(z+w.log(),y[:,4:],pos_weight=w,reduction='none').mean(-1)
    # Measure the actual VJP of the installed kernels, not an algebraically equivalent matrix product.
    da,dr=[torch.autograd.grad(l.mean(),z,retain_graph=True)[0] for l in (a,r)]
    z_grad,r_grad=da*len(y),dr*len(y)
    params=[f.key,f.value[1].weight,f.readout]
    main,reason=[torch.autograd.grad(l.mean(),params,retain_graph=True) for l in (a,r)]
    indirect=torch.autograd.grad(z,params,grad_outputs=da,retain_graph=True)
    need(torch.equal(indirect[-1][4:25],main[-1][4:25]),'Action path not reproduced')
    need(torch.equal(torch.autograd.grad(z,f.readout,grad_outputs=dr)[0],reason[-1]),'Reason path not reproduced')
    row=[]
    for full,through,own in zip(main[:2],indirect[:2],reason[:2]):
        direct=full-through
        row.extend((direct.norm(),own.norm(),F.cosine_similarity(direct.flatten(),own.flatten(),dim=0)))
    with torch.no_grad():
        w=(f.query@f.key).transpose(0,1)*f.layers.softmax(-1)[:,:,None]
        s=F.linear(raw.flatten(1,2),w.flatten(1)/8.)+f.loc(f.geo)
        t=(s.transpose(1,2)/2.5).softmax(2)
        need(torch.equal(t.reshape(len(t),29,144,25).sum(-1),g['att']),'Attention drift')
        entropy=-(t*t.clamp_min(1.e-20).log()).sum(-1)/math.log(3600.)
        peak=t.topk(25,2).values.sum(2)
        return g['z'].detach(),dict(z_grad=z_grad.detach(),r_grad=r_grad.detach(),entropy=entropy,peak=peak,
                 shared=torch.stack(row).unsqueeze(0),batch_n=torch.tensor([len(y)]))


@torch.no_grad()
def read_stats(ex,net,raw,y,t):
    _,x,i,j,_,_,s,parts,out,empty,mass=ex.plan(net,raw,raw.mean(2),1.)
    a=net['reader']
    rng=torch.Generator(device=raw.device).manual_seed(226019+t)
    noise=-torch.empty_like(s).exponential_(generator=rng).log()
    probe=(s.scatter(1,j,-torch.inf)*.5+noise).topk(8,1).indices
    diff,other=a.exchange_values(x,parts,a.content(ex.pick(raw,probe)),y,out)
    idx=(y[:,:4].long()*(1<<torch.arange(4,device=y.device))).sum(1)
    ce=F.cross_entropy(out['energy'],idx,reduction='none')
    alt=-other['energy'].log_softmax(-1).gather(-1,idx[:,None,None].expand(-1,8,1)).squeeze(-1)
    action=alt-ce[:,None]
    support=torch.stack((mass[:,:8].sum(1),mass[:,8:].sum(1),empty),2)
    need(torch.allclose(support.sum(2),torch.ones_like(empty),atol=1.e-5),'Stage mass')
    return out['z'],dict(support=support,d_action=action,d_reason=diff-action)


def run(root,source,exchange):
    from fate_oia.engine.ci26_base import (OrderedImages,atomic,digest_state,file_sha256,load,log,make_base,
        object_sha256,seed_all,truth)
    from fate_oia.engine.ci27_data import data,load_plan,split_indices
    from fate_oia.engine.ci27_replay import atomic_npz
    from fate_oia.engine.train_ci26 import source_id,check_batch_names
    parent=Path('../ci28_exchange01')
    m=json.loads((parent/'manifest.json').read_bytes())
    end=json.loads((parent/'COMPLETE.json').read_bytes())
    scan=Path('../ci27_scan01/data.json')
    need(m['source']==source_id() and m['identity']==end['identity'] and not end['smoke'] and not end['test']
         and file_sha256(exchange)==m['script'] and file_sha256(source)==m['ref'] and file_sha256(scan)==m['scan']
         and file_sha256(parent/'last.pth')==end['checkpoint'] and file_sha256(parent/'cal.npz')==end['files']['cal'],'Parent')
    spec=importlib.util.spec_from_file_location('ex',exchange)
    ex=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ex)
    ref=ex.load_source(source)
    cfg,opt,ds,_=data()
    g,split=load_plan(scan,ds)
    ids=split_indices(g,split,4)[1]
    with np.load(parent/'cal.npz',allow_pickle=False) as f:
        old={k:f[k] for k in ('idx','names','y','one_global','dynamic')}
    need(old['idx'].tolist()==ids and len(ids)==1312,'Order')
    seed_all(m['seed'])
    dino=make_base(cfg,opt).foundation.dino.eval().requires_grad_(False)
    ck=load(parent/'last.pth')
    model=ex.branches(torch.tensor(m['priors']),torch.ones(16)/16,ref.polarities()).cuda().eval()
    model.load_state_dict(ck['model'])
    need(digest_state(model.state_dict())==end['weights'] and digest_state(dino.state_dict())==end['backbone'],'Load')
    info=dict(script=file_sha256(Path(__file__)),source=m['source'],scan=m['scan'],test=False,parent=m['identity'],
              checkpoint=end['checkpoint'],cal=end['files']['cal'],n=len(ids),no_training=True,feature_cache=False)
    key=object_sha256(info)
    root.mkdir()
    atomic(root/'manifest.json',dict(identity=key,**info))
    log(root,'start',identity=key)
    loader=OrderedImages(ds,cfg,m['batch'],4,m['seed'])
    pos,rows=0,{}
    for t,b in enumerate(loader.order(ids)):
        n=check_batch_names([b],old['names'].tolist(),pos)
        ix=slice(pos,pos+n)
        y=truth(b).cuda()
        raw=ref.encode(dino,b).float()
        one,dx=grad_stats(ex,model['one'],raw,y)
        live,dy=read_stats(ex,model['dynamic'],raw,y,t)
        for k,v in (('one_global',one),('dynamic',live),('y',y.bool())):
            need(np.array_equal(old[k][ix],v.cpu().numpy()),'Exact replay: '+k)
        for k,v in {**dx,**dy}.items():
            rows.setdefault(k,[]).append(v.cpu().numpy())
        pos+=n
        if pos%600==0 or pos==len(ids):
            log(root,'probe',n=pos,exact=True)
    need(pos==len(ids) and digest_state(model.state_dict())==end['weights'] and
         digest_state(dino.state_dict())==end['backbone'],'State changed')
    sha=atomic_npz(root/'diagnostics.npz',idx=np.asarray(ids),**{k:np.concatenate(v) for k,v in rows.items()})
    atomic(root/'COMPLETE.json',dict(identity=key,files={'diagnostics':sha},n=pos,test=False,weights=end['weights']))
    log(root,'complete',n=pos,exact=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for k in ('root','source','exchange'):
        parser.add_argument('--'+k,type=Path,required=True)
    run(**vars(parser.parse_args()))
