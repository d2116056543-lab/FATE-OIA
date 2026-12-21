"""Paired, label-blind interventions on the same acquired first observation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fate_oia.engine.ci26_base import atomic, file_sha256, loader, replay, truth
from fate_oia.engine.ci26_bench import setup
from fate_oia.engine.ci26_compare import score
from fate_oia.engine.ci26_deploy import views
from fate_oia.engine.ci26_infer import restore
from fate_oia.models.ci26_policy import start, take


def split_effects(before, after, undo, written):
    if (undo[:, None] & written).any() or ((before != after) & ~written & ~undo[:, None]).any():
        raise AssertionError('Second-read change has no unique owner')
    write_only = torch.where(undo[:, None], before, after)
    rollback_only = torch.where(undo[:, None], after, before)
    if not torch.equal((write_only != before) | (rollback_only != before), after != before):
        raise ValueError('Invalid decomposition')
    return write_only, rollback_only


@torch.no_grad()
def collect(deployed, images):
    model,policy,dep = deployed
    ref = dep['ref']
    s = views(model,{'image':images},dep,True)
    st = start(s)
    last,(a,b) = policy(s,ref)
    first = a['after']
    rows = dict(orig=st['p'],first=first['p'],live=last['p'],spent=last['spent'],
                pregrant=a['price']['planned_permission'],grant=a['ins']['permission'][:,0])
    rows['second_write_only'],rows['second_undo_only'] = split_effects(first['p'],last['p'],
        b['decision']['undo'][:,0],b['decision']['approved'][:,0])
    for tag,record,t in [('a',a,0),('b',b,1)]:
        ins,obs,before = record['ins'],record['obs'],record['before']
        active = obs['active'][:,0]
        price = record['price']
        rows[tag+'_question'] = ins['question'][:,0]
        rows[tag+'_pred'] = price['predicted']
        rows[tag+'_active'] = active
        rows[tag+'_approval'] = record['decision']['approved'][:,0]
        rows[tag+'_pre'] = price['pre_risk']
        rows[tag+'_post'] = record['decision']['pi'][:,0]
        rows[tag+'_delta'] = obs['proposal'][:,0]
        rows[tag+'_permit'] = ins['permission'][:,0] & active[:,None]
        rows[tag+'_available'] = (price['one_gain'][...,::2]>0).any(1)
        rows[tag+'_partner'] = ins['partner'][:,0]
        rows[tag+'_has_pair'] = (rows[tag+'_permit'][:,:4].any(1) & rows[tag+'_permit'][:,4:].any(1))
        rows[tag+'_shared_approved'] = rows[tag+'_approval'][:,:4].any(1) & rows[tag+'_approval'][:,4:].any(1)
        # Translate both poles together. Preserve query, op, partner, permissions, first history and cost.
        alt = policy.rebind(s,before,t,dict(ins,centers=(ins['centers']+53)%144))
        legal = active & alt['legal'][:,0]
        alt_state,_ = policy.perform(s,before,t,alt,legal,ref)
        rows[tag+'_moved'] = torch.where(legal[:,None],alt_state['p'],record['after']['p'])
        rows[tag+'_matched'] = legal
        plain = dict(ins,permission=price['planned_permission'][:,None])
        full,_ = policy.perform(s,before,t,plain,active,ref)
        rows[tag+'_no_pregrant'] = full['p']
    # This is a true myopic baseline. Do not just truncate a navigation-selected plan.
    old = policy.navigation_ready.clone()
    try:
        policy.navigation_ready.fill_(False)
        greedy,_ = policy(s,ref,budget=1)
        rows['myopic'] = greedy['p']
        rows['myopic_spent'] = greedy['spent']
    finally:
        policy.navigation_ready.copy_(old)
    return {k:v.cpu().numpy() for k,v in rows.items()}


def report(data,tau):
    y = data['y']
    base = data['orig']>=tau
    result = dict(n=len(y),read_hist=np.bincount(data['spent'],minlength=3).tolist(),
                  myopic_reads=int(data['myopic_spent'].sum()),metrics={},diagnostics={})
    for mode in ('first','live','second_write_only','second_undo_only','a_moved','b_moved',
                 'a_no_pregrant','b_no_pregrant','myopic'):
        result['metrics'][mode] = score(y,base,data[mode]>=tau)
    for tag,before,after in [('a','orig','first'),('b','first','live')]:
        active = data[tag+'_active']
        row = dict(active=int(active.sum()),moved=int(data[tag+'_matched'].sum()),
                   shared_authority=int(data[tag+'_has_pair'].sum()),
                   shared_approved=int(data[tag+'_shared_approved'].sum()))
        for t,(task,sl) in enumerate([('action',slice(4)),('reason',slice(4,25))]):
            start_bits = data[before][:,sl]>=tau[sl]
            labels = y[:,sl]
            pos = data[tag+'_pred'][:,t*2]>0
            selected = data[tag+'_permit'][:,sl]
            approved = data[tag+'_approval'][:,sl]
            values = dict(positive_any=int((data[tag+'_available'][:,t]&active).sum()),
                          predicted_gain_on_active=int((pos&active).sum()),
                          selected=int(selected.sum()),selected_wrong=int((selected&(start_bits!=labels)).sum()),
                          target_questions=int((active&((data[tag+'_question']>=4)==bool(t))).sum()),
                          approved=int(approved.sum()))
            for name,mask in [('selected',selected),('approved',approved)]:
                if mask.any():
                    pre,post = [data[tag+'_'+k][:,sl][mask] for k in ('pre','post')]
                    values[name+'_brier_gain'] = float(np.mean((pre-labels[mask])**2-(post-labels[mask])**2))
            for mode in [after,tag+'_moved']+(['second_write_only','second_undo_only'] if tag=='b' else []):
                now = data[mode][:,sl]>=tau[sl]
                delta = now!=start_bits
                values[mode] = dict(corrected=int((delta&(now==labels)).sum()),harmed=int((delta&(now!=labels)).sum()),
                                    tp_change=(labels.astype(int)*(now.astype(int)-start_bits)).sum(0).tolist(),
                                    fp_change=((~labels).astype(int)*(now.astype(int)-start_bits)).sum(0).tolist())
            row[task] = values
        result['diagnostics'][tag] = row
    return result


def run(trial,source,dest):
    if dest.exists() or any(x.resolve() in dest.resolve().parents for x in (trial,source)):
        raise ValueError('Use a new output file outside each run')
    manifest = json.loads((trial/'manifest.json').read_bytes())
    if file_sha256(source/'best_base.pth') != manifest['reader_reference']['base_sha']:
        raise ValueError('Different source base')
    cfg,_,test,_,_ = setup(replay.load_config('configs/vetra_ci26.yaml'))
    deployed = restore(trial/'deployment.pth')
    rows,seen = [],[]
    for i,cpu in enumerate(loader(test,list(range(len(test))),cfg,manifest['batch'],6,manifest['seed'])):
        row = collect(deployed,cpu['image'].cuda())
        row['y'] = truth(cpu).bool().numpy()
        rows.append(row)
        seen.extend(cpu['file_name'])
        if (i+1)%50==0:
            print('ATTRIBUTION',len(seen),flush=True)
    data = {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    tau = deployed[2]['tau'].cpu().numpy()
    with np.load(source/'test/audit_best.npz',allow_pickle=False) as d:
        if not all(np.array_equal(d[k],v) for k,v in [('orig',data['orig']),('y',data['y']),('tau',tau),('names',seen)]):
            raise AssertionError('Source drift')
    with np.load(trial/'test/audit_best.npz',allow_pickle=False) as d:
        n = len(d['names'])
        if not np.array_equal(d['p'],data['live'][:n]) or not np.array_equal(d['spent'],data['spent'][:n]):
            raise AssertionError('Live replay mismatch')
    result = report(data,tau)
    result.update(smoke=manifest['smoke'],checkpoint=file_sha256(trial/'deployment.pth'),replayed=n)
    atomic(dest,result)
    print('ATTRIBUTION_DONE',len(seen),result['metrics']['live'],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for k in ('trial','source','dest'):
        parser.add_argument(k,type=Path)
    args = parser.parse_args()
    run(args.trial,args.source,args.dest)
