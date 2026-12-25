"""Frozen RGB audit of equal-budget second reads. Oracle rows are diagnostic only."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


@torch.no_grad()
def probe(ex, net, raw, y, seeds):
    means = raw.mean(2)
    _, x, i, j, _, signal, s, parts, out, _, _ = ex.plan(net, raw, means, 1.)
    a = net['reader']
    b = len(raw)
    row = torch.arange(b, device=raw.device)
    remaining = s.scatter(1, j, -torch.inf)
    alt = remaining.topk(128, 1).indices
    check(torch.isfinite(remaining.gather(1, alt)).all(), 'Overlapping cells')
    check((torch.diff(torch.cat((i, j, alt), 1).sort(1).values, dim=1) == 1).all(), 'Not a partition')
    unused = a.content(ex.pick(raw, alt))
    def read(u):
        return a.update(x, a.combine(u)[0])['z']
    anchor = tuple(t[:, :8] for t in parts)
    near = tuple(t[:, :8] for t in unused)
    base_risk = ex.risk(out, y, a.prior)
    result = dict(chosen=j, anchors=i, dynamic=out['z'], next8=read(ex.merge(anchor, near)),
                  all_cells=read(ex.merge(parts, unused)), risk=base_risk)
    for r in range(3):
        # Sample uniformly from the 136 non-anchor IDs without using the learned scores.
        ids = torch.cat((j, alt), 1).sort(1).values
        ix = torch.tensor(np.array([np.random.default_rng(int(k)+r*20000).choice(136,8,replace=False)
                                    for k in seeds]), device=raw.device, dtype=torch.long)
        result['random'+str(r)] = read(ex.merge(anchor, a.content(ex.pick(raw,ids.gather(1,ix)))))
    low = high = best_z = out['z']
    best_loss = base_risk
    diffs = []
    for h in range(8):
        sums = [v.sum(1,keepdim=True) - v[:, 8+h:9+h] + t for v,t in zip(parts,unused)]
        swapped = a.update(x, sums[0]/(sums[1]+a.empty.exp()).unsqueeze(-1))
        losses = ex.risk(swapped, y, a.prior)
        diffs.append(losses - base_risk[:,None])
        low = torch.minimum(low, swapped['z'].amin(1))
        high = torch.maximum(high, swapped['z'].amax(1))
        value, idx = losses.min(1)
        best_z = torch.where((value<best_loss)[:,None],swapped['z'][row,idx],best_z)
        best_loss = torch.minimum(value,best_loss)
    d = torch.stack(diffs, 1)
    # Among rejected cells a higher score should yield lower risk after the same removal.
    def concordance(order):
        risk = d.gather(2,order[:,None].expand(-1,8,-1))
        change = risk[:,:,64:] - risk[:,:,:64]
        return (.5+.5*change.sign()).mean((1,2))
    masked = a.choose(x,means,i,signal,0.)
    rank0 = masked.gather(1,alt).argsort(1,descending=True)
    rank1 = torch.arange(128,device=raw.device).expand(b,-1)
    result.update(min_z=low, max_z=high, oracle=best_z, oracle_risk=best_loss,
        win=(d>0).sum((1,2)), loss=(d<0).sum((1,2)), risk_gap=d.mean((1,2)),
        advantage=d.clamp_min(0).mean((1,2)), disadvantage=(-d).clamp_min(0).mean((1,2)),
        contrast=concordance(rank1), contrast_blank=concordance(rank0),
        best8_gain=d[:,:,:8].mean((1,2)),last8_gain=d[:,:,-8:].mean((1,2)))
    return result


@torch.no_grad()
def run(root,source,exchange):
    from fate_oia.engine.ci26_base import (OrderedImages,atomic,digest_state,file_sha256,load,log,make_base,
        object_sha256,seed_all,truth)
    from fate_oia.engine.ci27_data import data,load_plan,split_indices
    from fate_oia.engine.ci27_replay import atomic_npz
    from fate_oia.engine.train_ci26 import source_id,shuffled,check_batch_names
    parent=Path('../ci28_exchange01')
    m=json.loads((parent/'manifest.json').read_bytes())
    end=json.loads((parent/'COMPLETE.json').read_bytes())
    scan=Path('../ci27_scan01/data.json')
    check(file_sha256(source)==m['ref'] and file_sha256(exchange)==m['script'] and m['identity']==end['identity']
          and not m['test'] and not end['smoke'] and file_sha256(parent/'last.pth')==end['checkpoint']
          and file_sha256(parent/'outer.npz')==end['files']['outer'] and file_sha256(scan)==m['scan']
          and source_id()==m['source'],'Parent identity')
    spec=importlib.util.spec_from_file_location('trained_exchange',exchange)
    ex=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ex)
    ref=ex.load_source(source)
    cfg,opt,ds,_=data()
    seed_all(m['seed'])
    dino=make_base(cfg,opt).foundation.dino.eval().requires_grad_(False)
    ck=load(parent/'last.pth')
    check(digest_state(dino.state_dict())==end['backbone']==ck['backbone'] and ck['identity']==m['identity']
          and ck['step']==1556,'Backbone drift')
    model=ex.branches(torch.tensor(m['priors']),torch.ones(16)/16,ref.polarities()).cuda().eval()
    model.load_state_dict(ck['model'])
    check(digest_state(model.state_dict())==end['weights'],'Model drift')
    g,split=load_plan(scan,ds)
    ids=shuffled(split_indices(g,split,4)[2],23275)
    with np.load(parent/'outer.npz',allow_pickle=False) as file:
        old={k:file[k] for k in ('idx','names','y','anchors','chosen','dynamic')}
    check(ids==old['idx'].tolist() and len(ids)==3124,'Order')
    info=dict(script=file_sha256(Path(__file__)),source=m['source'],scan=m['scan'],test=False,parent=m['identity'],
              checkpoint=end['checkpoint'],outer=end['files']['outer'],n=len(ids),no_training=True,
              feature_cache=False,weights=end['weights'],per_image=1024,oracle='min training risk or keep')
    key=object_sha256(info)
    root.mkdir()
    atomic(root/'manifest.json',dict(identity=key,**info))
    log(root,'start',identity=key)
    images=OrderedImages(ds,cfg,m['batch'],4,m['seed'])
    rows={}
    pos=0
    for batch in images.order(ids):
        n=check_batch_names([batch],old['names'].tolist(),pos)
        ix=slice(pos,pos+n)
        y=truth(batch).cuda()
        raw=ref.encode(dino,batch).float()
        r=probe(ex,model['dynamic'],raw,y,ids[ix])
        r['y']=y.bool()
        for k,v in r.items():
            val=v.cpu().numpy()
            check(np.isfinite(val).all(),'Nonfinite '+k)
            if k in old:
                check(np.array_equal(val,old[k][ix]),'Frozen replay '+k)
            else:
                rows.setdefault(k,[]).append(val)
        pos+=n
        if pos%600==0 or pos==len(ids):
            log(root,'replay',n=pos,exact=True,swaps=pos*1024)
    check(pos==len(ids) and digest_state(model.state_dict())==end['weights'] and
          digest_state(dino.state_dict())==end['backbone'],'State changed')
    sha=atomic_npz(root/'swap.npz',idx=np.asarray(ids),**{k:np.concatenate(v) for k,v in rows.items()})
    atomic(root/'COMPLETE.json',dict(identity=key,files={'swap':sha},n=pos,test=False,weights=end['weights']))
    log(root,'complete',n=pos,exact=True,swaps=pos*1024)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for k in ('root','source','exchange'):
        parser.add_argument('--'+k,type=Path,required=True)
    run(**vars(parser.parse_args()))
