"""Replay split-track feedback against controls that cannot see first-read content."""
import argparse
import importlib.util
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def module(file, name):
    spec = importlib.util.spec_from_file_location(name, file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def size(sample):
    with Image.open(sample.image_path) as im:
        return str(im.size)


def local_slot(reader, parts, stage):
    a, na = reader.a.pool(parts[0], stage)
    r, nr = reader.r.pool(parts[1], stage)
    return torch.cat((na, nr), 1), torch.cat((a[:, :4], a[:, 4:] @ reader.residual.T, r), 1)


@torch.no_grad()
def measure(d, ex, arm, raw, groups):
    means = raw.mean(2)
    _,x,i,j,p,need,s,_,gate,parts,out = d.plan(ex,arm,raw,means,1.,1.)
    a = arm['reader']
    nom = a.demand_state(x, x, torch.ones_like(p['null']))
    dist = torch.cdist(x['z'].sigmoid(), x['z'].sigmoid())
    dist.masked_fill_(groups[:,None]==groups[None,:],torch.inf)
    donor = dist.argmin(1)
    require((groups[donor]!=groups).all(), 'Donor group')
    fake = a.update(x,a.content(raw[donor[:,None],i]),0)
    wrong = a.demand_state(x,fake,fake['null'])
    def route(state,scale=1.):
        return a.choose(x,means,i,state,scale)[0]
    base = route(need,0.)
    uniform = route(torch.ones_like(need))
    pre = route(nom)
    false = route(wrong)
    def sd(v):
        return v[torch.isfinite(base)].view(len(raw),136).std(1,unbiased=False)
    def replay(ids, mask):
        require((torch.diff(torch.cat((i,ids),1).sort(1).values,dim=1)>0).all(),'Duplicate')
        return a.update(p,a.content(ex.pick(raw,ids)),1,mask)['z']
    ids = pre.topk(8,1).indices
    blind = .25+1.5*nom
    ns,first = local_slot(a,a.content(ex.pick(raw,i)),0)
    nt,second = local_slot(a,parts,1)
    return dict(live=out['z'],live_first=p['z'],chosen=j,anchors=i,donor_group=groups[donor],
                wrong_route_ids=false.topk(8,1).indices,uniform_ids=uniform.topk(8,1).indices,
                no_route_ids=base.topk(8,1).indices,prior_ids=ids,prior_route=replay(ids,gate),
                prior_gate=replay(j,blind),prior_both=replay(ids,blind),false_gate=replay(j,.25+1.5*wrong),
                scale=torch.stack([sd(base),sd(uniform-base),sd(s-uniform),sd(s-pre),sd(s-false)],1),
                null_first=ns,null_second=nt,signal_first=first,signal_second=second,
                needs=need,prior_needs=nom,false_needs=wrong)


@torch.no_grad()
def run(root,source,exchange,addon,parent,views):
    from fate_oia.engine.ci26_base import (OrderedImages,atomic,digest_state,file_sha256,load,log,
                                          make_base,object_sha256,seed_all,truth)
    from fate_oia.engine.ci27_data import data,load_plan,split_indices
    from fate_oia.engine.ci27_replay import atomic_npz
    from fate_oia.engine.train_ci26 import source_id,shuffled,check_batch_names
    m = json.loads((parent/'manifest.json').read_bytes())
    end = json.loads((parent/'COMPLETE.json').read_bytes())
    scan = Path('../ci27_scan01/data.json')
    require(m['source']==source_id() and m['identity']==end['identity'] and not end['test'] and
            end['steps']==1556 and file_sha256(parent/'last.pth')==end['checkpoint'] and
            m['addon']==file_sha256(addon) and m['ref']==file_sha256(source) and m['exchange']==file_sha256(exchange)
            and file_sha256(scan)==m['scan'] and file_sha256(parent/'outer.npz')==end['files']['outer'],'Parent')
    d = module(addon,'demand')
    ex = module(exchange,'exchange')
    ref = ex.load_source(source)
    cfg,opt,ds,_ = data()
    g,split = load_plan(scan,ds)
    group = np.unique(g,return_inverse=True)[1].reshape(-1)
    ids = shuffled(split_indices(g,split,4)[2],23275)
    info = dict(script=file_sha256(Path(__file__)),source=m['source'],scan=m['scan'],test=False,
                parent=m['identity'],checkpoint=end['checkpoint'],outer=end['files']['outer'],
                no_training=True,feature_cache=False,weights=end['weights'],views=file_sha256(views))
    key = object_sha256(info)
    root.mkdir()
    atomic(root/'manifest.json',dict(identity=key, **info))
    with ThreadPoolExecutor(max_workers=6) as pool:
        sizes = dict(Counter(pool.map(size,ds.samples)))
    log(root,'input_sizes',sizes=sizes,train=len(ds))
    pix = module(views,'views')
    pixel = dict(eligible=False)
    if len(sizes)==1:
        with Image.open(ds.samples[0].image_path) as im:
            width,height = im.size
        if width>640 and height>360 and width*9==height*16:
            registration = pix.check_geometry(height,width,'cuda')
            def rgb(i):
                with Image.open(ds.samples[i].image_path) as im:
                    a = im.convert('RGB')
                    b = a.resize((640,360), Image.BILINEAR)
                    return np.asarray(a),np.asarray(b)
            fit,cal,_ = split_indices(g,split,4)
            unique = {}
            for i in shuffled(sorted(set(fit)-set(cal)),292201):
                unique.setdefault(g[i],i)
            sample = list(unique.values())[:768]
            stats = []
            with ThreadPoolExecutor(max_workers=4) as pool:
                for start in range(0,len(sample),12):
                    pair = list(pool.map(rgb,sample[start:start+12]))
                    hi,lo = [torch.as_tensor(np.stack(q),device='cuda').permute(0,3,1,2).float() for q in zip(*pair)]
                    stats.append(pix.pixel_metrics(hi,lo).cpu().numpy())
            matrix = np.concatenate(stats)
            require(len(sample)==768 and np.isfinite(matrix).all(),'Pixel inputs')
            pixel = dict(eligible=bool(np.median(matrix[:,:,1])>.25),n=len(sample),digest=object_sha256(sample),
                registration=registration,mean=matrix.mean((0,1)).tolist(),by_view=matrix.mean(0).tolist(),
                quantiles=np.quantile(matrix,[.05,.5,.95],axis=(0,1)).tolist())
    log(root,'pixel_screen',**pixel)
    seed_all(m['seed'])
    dino = make_base(cfg,opt).foundation.dino.eval().requires_grad_(False)
    ck = load(parent/'last.pth')
    require(ck['identity']==m['identity'] and ck['step']==1556,'Checkpoint')
    model = d.build(ex,exchange,torch.full((25,),.5),torch.ones(16)/16,ref.polarities()).cuda().eval()
    model.load_state_dict(ck['model'])
    def stable():
        require(digest_state(model.state_dict())==end['weights'] and digest_state(dino.state_dict())==end['backbone'],'Weights')
    stable()
    with np.load(parent/'outer.npz',allow_pickle=False) as f:
        old = {k:f[k] for k in ('idx','y','names','group','live','live_first','chosen','anchors','donor_group',
                                'no_route_ids','wrong_route_ids','uniform_ids')}
    require(ids==old['idx'].tolist() and len(ids)==3124,'Order')
    loader = OrderedImages(ds,cfg,m['batch'],4,m['seed'])
    pos,rows = 0,{}
    for b in loader.order(ids):
        n = check_batch_names([b],old['names'].tolist(),pos)
        ix = slice(pos,pos+n)
        groups = torch.as_tensor(group[ids[ix]],device='cuda')
        vals = measure(d,ex,model['live'],ref.encode(dino,b).float(),groups)
        vals.update(y=truth(b).bool(),group=groups)
        for k,v in vals.items():
            t = v.cpu().numpy()
            require(np.isfinite(t).all(),'Nonfinite '+k)
            if k in old:
                require(np.array_equal(t,old[k][ix]),'Replay mismatch '+k)
            else:
                rows.setdefault(k,[]).append(t)
        pos += n
        if pos%600==0 or pos==len(ids):
            log(root,'replay',n=pos,exact=True)
    require(pos==len(ids),'Incomplete')
    stable()
    sha = atomic_npz(root/'trace.npz',idx=np.asarray(ids),**{k:np.concatenate(v) for k,v in rows.items()})
    atomic(root/'COMPLETE.json',dict(identity=key,files={'trace':sha},sizes=sizes,pixel=pixel,n=pos,test=False,weights=end['weights']))
    log(root,'complete',n=pos,exact=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('root','source','exchange','addon','parent','views'):
        p.add_argument('--'+k,type=Path,required=True)
    run(**vars(p.parse_args()))
