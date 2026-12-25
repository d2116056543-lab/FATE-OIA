"""Test local softmax saturation with archived RGB predictions and counterfactual re-reads."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


def load_module(src,name):
    spec=importlib.util.spec_from_file_location(name,src)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def local_scores(layer,views):
    k,t=layer.proj(views).split((64,96),-1)
    t=t-t[:,:,:1]
    t=t-t.mean(2,keepdim=True)
    return (F.linear(k,layer.query)/8.).transpose(2,3),t


def stable_content(self,views):
    # Separate within-cell spatial contrast from between-cell confidence. No subtraction of masses.
    raw,values=local_scores(self,views)
    mean=raw.mean(-1,keepdim=True)
    shape=raw-mean
    shape=shape*torch.rsqrt(1.+shape.square().mean(-1,keepdim=True))
    mass=25.*(2.*torch.tanh(mean/2.)).exp()
    p=shape.softmax(-1)*mass
    return p@values,p.sum(-1)


def summarize(layer,views,parts,stage):
    s,v=local_scores(layer,views)
    capped=s.clamp(-16,16)
    p=capped.exp()
    if not torch.equal(p@v,parts[0]) or not torch.equal(p.sum(-1),parts[1]):
        raise ValueError('Readout mismatch')
    m=layer.empty[stage].exp()
    def mean(t):
        return t.float().mean((1,3))
    def reduce(t):
        return t.float().mean(1)
    return torch.stack((mean(s),mean(s<=-16),mean(s>=16),reduce(s.std(-1,unbiased=False)),
        reduce(capped.std(-1,unbiased=False)),reduce(capped.amax(-1)==capped.amin(-1)),
        m/(p.sum(-1).sum(1)+m)),2)


@torch.no_grad()
def capture(d,ex,net,raw):
    _,x,i,j,p,_,_,_,mask,parts,out=d.plan(ex,net,raw,raw.mean(2),1.,1.)
    a=net['reader']
    summaries=[]
    repaired=[]
    for step,ids in enumerate([i,j]):
        v=ex.pick(raw,ids)
        chunks=parts if step else a.content(v)
        summaries.append(torch.cat([summarize(layer,v,t,step) for layer,t in zip((a.a,a.r),chunks)],1))
        repaired.append((stable_content(a.a,v),chunks[1]))
    one=a.update(x,repaired[0],0)
    changed=a.update(one,repaired[1],1,mask)
    new,na=a.a.pool(repaired[1][0],1)
    before,_=a.a.pool(parts[0],1)
    if not torch.equal(changed['z'][:,4:],out['z'][:,4:]):
        raise ValueError('Reason effect from action-only operation')
    return dict(live=out['z'],anchors=i,chosen=j,stats=torch.stack(summaries,1),new=changed['z'],
                new_null=na,signal=new,old_signal=before)


@torch.no_grad()
def run(root,source,exchange,addon):
    from fate_oia.engine.ci26_base import (OrderedImages,atomic,digest_state,file_sha256,load,log,
                                          make_base,object_sha256,seed_all,truth)
    from fate_oia.engine.ci27_data import data,load_plan,split_indices
    from fate_oia.engine.ci27_replay import atomic_npz
    from fate_oia.engine.train_ci26 import source_id,shuffled,check_batch_names
    parent=Path('../ci28_demand02')
    m=json.loads((parent/'manifest.json').read_bytes())
    end=json.loads((parent/'COMPLETE.json').read_bytes())
    scan=Path('../ci27_scan01/data.json')
    if not (m['source']==source_id() and m['identity']==end['identity'] and not end['test'] and
            end['steps']==1556 and file_sha256(parent/'last.pth')==end['checkpoint'] and
            m['addon']==file_sha256(addon) and m['ref']==file_sha256(source) and m['exchange']==file_sha256(exchange)
            and file_sha256(scan)==m['scan'] and file_sha256(parent/'outer.npz')==end['files']['outer']):
        raise ValueError('Parent')
    d=load_module(addon,'demand')
    ex=load_module(exchange,'exchange')
    ref=ex.load_source(source)
    cfg,opt,ds,_=data()
    g,split=load_plan(scan,ds)
    ids=shuffled(split_indices(g,split,4)[2],23275)
    info=dict(script=file_sha256(Path(__file__)),source=m['source'],scan=m['scan'],test=False,
        parent=m['identity'],checkpoint=end['checkpoint'],outer=end['files']['outer'],
        no_training=True,feature_cache=False,weights=end['weights'],scope='Only change action pooling, fixed addresses and gates')
    key=object_sha256(info)
    root.mkdir()
    atomic(root/'manifest.json',dict(identity=key,**info))
    seed_all(m['seed'])
    dino=make_base(cfg,opt).foundation.dino.eval().requires_grad_(False)
    ck=load(parent/'last.pth')
    model=d.build(ex,exchange,torch.full((25,),.5),torch.ones(16)/16,ref.polarities()).cuda().eval()
    model.load_state_dict(ck['model'])
    with np.load(parent/'outer.npz',allow_pickle=False) as f:
        old={k:f[k] for k in ('idx','y','names','live','chosen','anchors')}
    if digest_state(model.state_dict())!=end['weights'] or ids!=old['idx'].tolist() or len(ids)!=3124:
        raise ValueError('Model or order')
    loader=OrderedImages(ds,cfg,m['batch'],4,m['seed'])
    pos,rows=0,{}
    for b in loader.order(ids):
        n=check_batch_names([b],old['names'].tolist(),pos)
        ix=slice(pos,pos+n)
        values=capture(d,ex,model['live'],ref.encode(dino,b).float())
        values['y']=truth(b).bool()
        for k,v in values.items():
            t=v.cpu().numpy()
            if not np.isfinite(t).all() or (k in old and not np.array_equal(t,old[k][ix])):
                raise ValueError('Replay '+k)
            if k not in old:
                rows.setdefault(k,[]).append(t)
        pos+=n
        if pos%900==0 or pos==len(ids):
            log(root,'replay',n=pos,exact=True)
    if pos!=3124 or digest_state(model.state_dict())!=end['weights'] or digest_state(dino.state_dict())!=end['backbone']:
        raise ValueError('Final state')
    sha=atomic_npz(root/'stats.npz',idx=np.asarray(ids),**{k:np.concatenate(v) for k,v in rows.items()})
    atomic(root/'COMPLETE.json',dict(identity=key,files={'stats':sha},n=pos,test=False,weights=end['weights']))
    log(root,'complete',n=pos,exact=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','source','exchange','addon'):
        p.add_argument('--'+k,type=Path,required=True)
    run(**vars(p.parse_args()))
