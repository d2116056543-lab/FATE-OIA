"""Conditional label residuals before vs after mixing layers and poles. No feature files."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from threadpoolctl import threadpool_limits

from fate_oia.engine.ci26_anchor import source_folds
from fate_oia.engine.ci26_base import atomic, file_sha256, loader, object_sha256, prefix, replay, truth
from fate_oia.engine.ci26_bench import setup
from fate_oia.engine.ci26_deploy import views
from fate_oia.engine.ci26_information import grade
from fate_oia.engine.ci26_infer import restore
from fate_oia.engine.ci26_learn import reader_splits
from fate_oia.engine.ci26_residual import disjoint_sites
from fate_oia.models.ci26_policy import choose, margin, start


def statistics(context, targets, signals, weight):
    # Partial covariance via sufficient statistics, never retain per-image embeddings.
    c = torch.cat((torch.ones_like(context[...,:1]),context),-1).double().transpose(0,1)
    cy = torch.cat((c,targets.double().T[...,None]),-1)
    w = weight.double().T.unsqueeze(-1)
    return {'state':c.transpose(1,2)@(w*cy), **{
        k:(w*cy).transpose(1,2)@v.double().transpose(0,1) for k,v in signals.items()}}


def fit(stats):
    g = stats['state']
    eye = torch.eye(g.size(1),device=g.device,dtype=g.dtype)
    eye[0,0] = 0.
    coeff = torch.linalg.solve(g[:,:,:-1]+eye*1.e-4,g[:,:,-1:])
    def direction(z):
        residual = z[:,-1]-(coeff*z[:,:-1]).sum(1)
        return F.normalize(residual,dim=-1).float()
    return {k:direction(v) for k,v in stats.items() if k!='state'}


def summarize(v):
    # [batch,label,polarity,layer,channel]. A single learned scalar per arm.
    gap = v[:,:,0]-v[:,:,1]
    return dict(hp=gap[:,:,2]-gap[:,:,0], dc=gap.mean(2), split_layers=gap.flatten(2),
                split_poles=v.flatten(2), positive=v[:,:,0].flatten(2), negative=v[:,:,1].flatten(2))


def measurements(pol,s):
    st = start(s)
    ids = torch.arange(25,device=st['z'].device).expand(len(st['z']),-1)*4
    menu = pol.menu(s,st,0)
    ins = choose(menu,ids)
    _,other = disjoint_sites(pol.reader,ins,1)
    r = torch.arange(len(ids),device=ids.device)[:,None,None,None,None]
    layers = torch.arange(3,device=ids.device)[None,None,None,:,None]
    def poles(field,sites):
        ix = sites[...,None,None]+pol.reader.offset
        v = field[r,layers,ix].float().mean(-2)
        return F.layer_norm(v,(v.shape[-1],))
    m = margin(s,st)
    risk = pol.steps[0].approval.before(s,st)
    u = torch.cat((m.clamp(-5,5)[:,None].expand(-1,25,-1),risk[...,None],risk.sigmoid()[...,None]),-1)
    signals = dict(nodes=s['nodes'],keys=ins['key'].flatten(2))
    for label,field in [('conditioned',s['detail']),('native',s['raw'])]:
        for name,x in summarize(poles(field,ins['sites'])).items():
            signals[label+'_'+name] = x
        moved = poles(field,other).flatten(2)
        signals[label+'_moved'] = moved
    return m,risk,u,signals


def subsets(ds,split,assignment):
    used = {prefix(n) for k in ('approval','proposal','route','C') for n in assignment[k]}
    # Only unassigned proposal sources fit the diagnostic. Route images never fit directions.
    train = [i for i in split['proposal'] if prefix(ds.samples[i].file_name) not in used]
    hold = split['route']
    src = lambda ids: {prefix(ds.samples[i].file_name) for i in ids}
    if not train or not hold or src(train)&src(hold) or src(hold)&{
            prefix(n) for k in ('approval','proposal','C') for n in assignment[k]}:
        raise ValueError('Need independent reader directions and investigation sources')
    return train,hold


@torch.no_grad()
def run(root,dest):
    if dest.exists() or root.resolve() in dest.resolve().parents:
        raise ValueError('Preserve training and prior diagnostics')
    meta = json.loads((root/'manifest.json').read_bytes())
    if not meta['smoke']:
        raise ValueError('Requires unused training-side sources')
    cfg,ds,_,groups,_ = setup(replay.load_config('configs/vetra_ci26.yaml'))
    split = reader_splits(ds,groups,meta['config']['repair'])
    assignment = json.loads((root/'reader_split.json').read_bytes())['names']
    fitted,hold = subsets(ds,split,assignment)
    model,pol,dep = restore(root/'deployment.pth')
    stats,output = {},[]
    for learning,ids in [(True,fitted),(False,hold)]:
        seen = []
        for i,cpu in enumerate(loader(ds,ids,cfg,15,3,meta['seed'])):
            s = views(model,dict(image=cpu['image'].cuda()),dep,True)
            m,risk,u,x = measurements(pol,s)
            y = truth(cpu).to(m.device)
            if learning:
                for k,v in statistics(u,y,x,.2+torch.exp(-m.abs())).items():
                    if k in stats:
                        stats[k].add_(v)
                    else:
                        stats[k] = v
            else:
                scores = {k:(v*weights[k]).sum(-1,keepdim=True) for k,v in x.items()}
                for key in ('native','conditioned'):
                    w = weights[key+'_split_poles']
                    scores[key+'_moved_locked'] = (x[key+'_moved']*w).sum(-1,keepdim=True)
                    scores[key+'_localized'] = scores[key+'_split_poles']-scores[key+'_moved_locked']
                output.append({k:v.cpu().numpy() for k,v in dict(y=y,m=m,risk=risk,**scores).items()})
            seen.extend(cpu['file_name'])
            del s,x
            if (i+1)%50==0:
                print('POLAR',learning,len(seen),len(ids),flush=True)
        if seen!=[ds.samples[j].file_name for j in ids] or len(set(seen))!=len(ids):
            raise ValueError('Image order or membership changed')
        if learning:
            weights = fit(stats)
            stats.clear()
    with threadpool_limits(limits=1):
        report = grade({k:np.concatenate([r[k] for r in output]) for k in output[0]},source_folds(seen))
    report.update(fit=len(fitted),hold=len(hold),order=object_sha256([fitted,hold]),
                  model=file_sha256(root/'deployment.pth'),scope='Training only. Frozen base saw all rows. '
                  'Proposal directions never see route sources. Five-fold scalar calibration on route. '
                  'All labels probed, not a deployable budget. Localized uses a second read.')
    atomic(dest,report)
    for k in ('action','reason'):
        print(k,{n:round(r['bce_gain'],6) for n,r in report[k]['arms'].items()},flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('dest',type=Path)
    args = parser.parse_args()
    run(args.root,args.dest)
