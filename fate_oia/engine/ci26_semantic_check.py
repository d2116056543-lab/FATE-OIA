"""Factorial, inference-only interventions on the reader. No updates or threshold search."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from fate_oia.engine.ci26_base import atomic, file_sha256, loader, prefix, replay, truth
from fate_oia.engine.ci26_bench import setup
from fate_oia.engine.ci26_compare import score
from fate_oia.engine.ci26_deploy import views
from fate_oia.engine.ci26_eval import paired
from fate_oia.engine.ci26_infer import restore
from fate_oia.models.ci26_semantics import ARMS, bind_reader
from fate_oia.models.ci26_policy import start


@torch.no_grad()
def run(root,base,dest):
    if dest.exists() or any(p.resolve() in dest.resolve().parents for p in (root,base)):
        raise ValueError('Preserve original outputs')
    cfg,_,test,_,_ = setup(replay.load_config('configs/vetra_ci26.yaml'))
    manifest = json.loads((root/'manifest.json').read_bytes())
    source = manifest['reader_reference']
    if source['base_sha']!=file_sha256(base/'best_base.pth'):
        raise ValueError('Different frozen base')
    model,p,dep = restore(root/'deployment.pth')
    variants = {k:copy.deepcopy(p) for k in ARMS}
    for arm,pol in variants.items():
        bind_reader(pol.reader,arm)
    ref,tau = dep['ref'],dep['tau']
    labels,names,orig = [],[],[]
    outcomes = {k:[] for k in variants}
    for i,cpu in enumerate(loader(test,list(range(len(test))),cfg,15,3,20260806)):
        s = views(model,dict(image=cpu['image'].cuda()),dep,True)
        orig.append(s['p0'].cpu().numpy())
        for arm,policy in variants.items():
            menu = policy.menu(s,start(s),0)
            if arm=='legacy':
                reference = menu
            sites = (menu['sites']!=reference['sites']).any(2)
            partners = menu['partner']!=reference['partner']
            state,steps = policy(s,ref)
            a,b = steps
            first = a['ins']
            if arm=='legacy':
                earlier = first
                original_reads = state['spent']
            overlap = (original_reads>0)&(state['spent']>0)
            changed = (first['sites']!=earlier['sites']).any((1,2)) | (first['index']!=earlier['index']).any(1)
            pair = torch.stack([r['decision']['approved'].sum((1,2))==2 for r in steps],1)
            row = dict(p=state['p'],reads=state['spent'],partner=partners.sum(1),locations=sites.sum(1),
                       overlap=overlap,changed=changed&overlap,both_writes=pair.sum(1))
            outcomes[arm].append({k:v.cpu().numpy() for k,v in row.items()})
        names.extend(cpu['file_name'])
        labels.append(truth(cpu).bool().numpy())
        del s,steps,state
        if (i+1)%50==0:
            print('SEMANTICS',len(names),flush=True)
    y = np.concatenate(labels)
    orig = np.concatenate(orig)
    cut = tau.cpu().numpy()
    if len(names)!=4572 or len(set(names))!=4572:
        raise ValueError('Wrong test split')
    with np.load(base/'test/audit_best.npz',allow_pickle=False) as f:
        if not all(np.array_equal(f[k],a) for k,a in [('names',names),('orig',orig),('y',y),('tau',cut)]):
            raise ValueError('Changed base prediction, truth, threshold or order')
    values = {k:{f:np.concatenate([r[f] for r in rows]) for f in rows[0]} for k,rows in outcomes.items()}
    with np.load(root/'test/audit_best.npz',allow_pickle=False) as f:
        n = len(f['names'])
        if not (list(f['names'])==names[:n] and np.array_equal(values['legacy']['p'][:n],f['p'])
                and np.array_equal(values['legacy']['reads'][:n],f['spent'])):
            raise ValueError('Legacy endpoint failed replay')
    bits = {k:v['p']>=cut for k,v in values.items()}
    results = {}
    for arm,v in values.items():
        flips = bits[arm]!=bits['legacy']
        results[arm] = dict(score=score(y,orig>=cut,bits[arm]),reads=np.bincount(v['reads'],minlength=3).tolist(),
            different_bits=[int(flips[:,:4].sum()),int(flips[:,4:].sum())],
            **{k:int(v[k].sum()) for k in ('partner','locations','overlap','changed','both_writes')})
        print(arm,results[arm],flush=True)
    preds = dict(bits)
    preds['live'] = preds.pop('both')
    delta = paired(y,preds,[prefix(n) for n in names],5000,24251)
    atomic(dest,dict(rows=len(y),legacy_replayed=n,identity=manifest['identity'],model=file_sha256(root/'deployment.pth'),
                     arms=results,paired_both_minus_control=delta,
                     scope='Frozen legacy reader, free stopping. A sensitivity check, not a retrained comparison.'))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for arg in ('root','base','dest'):
        parser.add_argument(arg,type=Path)
    args = parser.parse_args()
    run(args.root,args.base,args.dest)
