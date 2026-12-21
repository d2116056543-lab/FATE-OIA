"""Training-only, grouped test of local evidence conditional on the existing reader state."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from threadpoolctl import threadpool_limits

from fate_oia.engine.ci26_anchor import source_folds
from fate_oia.engine.ci26_base import atomic, file_sha256, loader, prefix, replay, truth
from fate_oia.engine.ci26_bench import setup
from fate_oia.engine.ci26_conditional import predict_folds
from fate_oia.engine.ci26_deploy import views
from fate_oia.engine.ci26_infer import restore
from fate_oia.engine.ci26_learn import reader_splits
from fate_oia.engine.ci26_residual import disjoint_sites
from fate_oia.models.ci26_policy import choose, margin, start
from fate_oia.models.ci26_scene import refine


def descriptors(trunk,s,reader,sites):
    # Contrast two paid supports in the primary classifier's own coordinate system.
    ix = sites[...,None,None]+reader.offset
    rows = torch.arange(len(ix),device=ix.device)[:,None,None,None,None]
    layers = torch.arange(3,device=ix.device)[None,None,None,:,None]
    x = s['raw'][rows,layers,ix].float().mean(-2)
    diff = x[:,:,0]-x[:,:,1]
    z = s['nodes']
    def measure(d):
        v = F.linear(d,trunk.value_proj.weight)
        pos,neg = z+.5*v,z-.5*v
        a = trunk.action_visual_head(pos[:,:4])-trunk.action_visual_head(neg[:,:4])
        b = F.linear(v[:,4:],trunk.logit_head.weight)
        readout = torch.cat((a,b),1).squeeze(-1)
        return torch.stack((readout,F.cosine_similarity(z,v,dim=-1),v.norm(dim=-1)),2)
    return measure(diff.mean(2)),measure((diff[:,:,2]-diff[:,:,0])*.5)


def features(model,pol,s):
    st = start(s)
    menu = pol.menu(s,st,0)
    ids = torch.arange(25,device=st['z'].device).expand(len(st['z']),-1)*4
    ins = choose(menu,ids)
    obs = pol.observe(s,st,0,ins,ins['legal'])
    a = s['label_map'].argmax(-1)
    b = torch.where(a==ins['centers'][...,1],ins['centers'][...,0],ins['centers'][...,1])
    target = torch.stack((a,b),-1)
    pinned = refine(s['label_attention'],target,pol.reader)
    _,moved = disjoint_sites(pol.reader,ins,1)
    result = dict(m=margin(s,st),risk=pol.steps[0].approval.before(s,st),
                  proposal=obs['proposal'].diagonal(dim1=1,dim2=2)[...,None])
    for key,sites in [('guided',ins['sites']),('peak',pinned),('moved',moved),('private',choose(menu,ids+2)['sites'])]:
        dc,hp = descriptors(model.foundation.trunk,s,pol.reader,sites)
        result[key+'_dc'] = dc
        result[key+'_hp'] = hp
    return result


def grade(x,fold):
    y,m = x.pop('y'),x.pop('m')
    risk = x.pop('risk')
    if not all(np.isfinite(v).all() for v in [y,m,risk,*x.values()]):
        raise ValueError('Non-finite diagnostic input')
    scores = {}
    for j in range(25):
        state = np.column_stack((m.clip(-5,5),risk[:,j]))
        for k,extra in [('state',None),*x.items()]:
            pred = predict_folds(state if extra is None else np.column_stack((state,extra[:,j])),y[:,j],fold)
            scores.setdefault(k,np.zeros_like(y,dtype=float))[:,j] = np.logaddexp(0.,pred)-pred*y[:,j]
    base = scores.pop('state')
    report = {}
    for task,sl in [('action',slice(4)),('reason',slice(4,25))]:
        mask = np.abs(m[:,sl])<=1.5
        data = {}
        for k,v in scores.items():
            gain = (base-v)[:,sl]
            per = (gain*mask).sum(0)/np.maximum(1,mask.sum(0))
            data[k] = dict(bce_gain=float(gain[mask].mean()),macro=float(per.mean()),labels=per.tolist(),
                fold_gain=[float(gain[mask&(fold[:,None]==i)].mean()) for i in range(5)])
        report[task] = dict(bits=int(mask.sum()),arms=data)
    return report


@torch.no_grad()
def run(root,dest):
    if dest.exists() or root.resolve() in dest.resolve().parents:
        raise ValueError('Preserve prior runs')
    meta = json.loads((root/'manifest.json').read_bytes())
    opt = meta['config']
    cfg,ds,_,split,_ = setup(replay.load_config('configs/vetra_ci26.yaml'))
    ids = reader_splits(ds,split,opt['repair'])['route']
    model,pol,dep = restore(root/'deployment.pth')
    names = [ds.samples[i].file_name for i in ids]
    roles = json.loads((root/'reader_split.json').read_bytes())['names']
    if set(map(prefix,names)) & set(map(prefix,roles['proposal']+roles['approval']+roles['C'])):
        raise ValueError('Fitting and probing sources intersect')
    batches,seen = [],[]
    for i,cpu in enumerate(loader(ds,ids,cfg,15,3,meta['seed'])):
        s = views(model,dict(image=cpu['image'].cuda()),dep,True)
        row = features(model,pol,s)
        row['y'] = truth(cpu)
        batches.append({k:v.cpu().numpy() for k,v in row.items()})
        seen.extend(cpu['file_name'])
        del s,row
        if (i+1)%50==0:
            print('INFORMATION',len(seen),flush=True)
    if seen!=names or len(set(names))!=len(ids):
        raise ValueError('Incorrect membership')
    fold = source_folds(names)
    with threadpool_limits(limits=1):
        report = grade({k:np.concatenate([r[k] for r in batches]) for k in batches[0]},fold)
    report.update(rows=len(names),folds=np.bincount(fold).tolist(),sha=file_sha256(root/'deployment.pth'),
                  scope='Training route only. Base saw training rows. No policy fitted, no thresholds changed.')
    atomic(dest,report)
    for k in ('action','reason'):
        print(k,{name:round(row['bce_gain'],6) for name,row in report[k]['arms'].items()},flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('dest',type=Path)
    args = parser.parse_args()
    run(args.root,args.dest)
