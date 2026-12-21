"""Paired, label-blind interventions on the same acquired first observation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fate_oia.engine.ci26_base import atomic, file_sha256, loader, replay, truth, prefix
from fate_oia.engine.ci26_bench import setup
from fate_oia.engine.ci26_compare import score
from fate_oia.engine.ci26_deploy import views
from fate_oia.engine.ci26_infer import restore
from fate_oia.models.ci26_policy import start, take, choose
from fate_oia.models.ci26_repair import valid_channels
from fate_oia.engine.ci26_eval import paired


def split_effects(before, after, undo, written):
    if (undo[:, None] & written).any() or ((before != after) & ~written & ~undo[:, None]).any():
        raise AssertionError('Second-read change has no unique owner')
    write_only = torch.where(undo[:, None], before, after)
    rollback_only = torch.where(undo[:, None], after, before)
    if not torch.equal((write_only != before) | (rollback_only != before), after != before):
        raise ValueError('Invalid decomposition')
    return write_only, rollback_only


def net_choice(gain, legal, fees, priority):
    """Keep task safety constraints but include costs when comparing different horizons."""
    ok = legal & (gain >= 0).all(-1) & (gain[..., ::2] > 0).any(-1)
    net = ((gain * priority).sum(-1) - fees).masked_fill(~ok, -torch.inf)
    best = net.amax(-1, keepdim=True)
    idx = fees.masked_fill(net != best, torch.inf).argmin(-1)
    return idx, best[:, 0] > 0


def price_control(policy, s, st, ref):
    menu = policy.menu(s, st, 0)
    prices = policy.price(s, st, 0, menu, ref)
    g = torch.cat((prices['one_gain'], prices['gain']), 1)
    cost = torch.full_like(prices['more'], policy.opt['cost_per_read'])
    fees = torch.cat((cost, cost*(1+prices['more'].sigmoid())), 1)
    idx, go = net_choice(g, menu['legal'].repeat(1,2), fees, ref['priority'])
    k = cost.size(1)
    inst = choose(menu, idx % k)
    inst['permission'] &= take(prices['grant'], (idx % k)[:,None])
    now, _ = policy.perform(s, st, 0, inst, go, ref)
    next_ins, more, _ = policy.select(s, now, 1, ref)
    last, _ = policy.perform(s, now, 1, next_ins, go & more & (idx >= k), ref)
    return last, idx % k, go & (idx < k)


def content_control(policy, s, st, ref, path, mode):
    # Hold both questions, roles, permissions and read counts fixed. In the displaced
    # control only the paid vectors change; the router still sees the original keys.
    for t,rec in enumerate(path):
        inst = policy.rebind(s,st,t,rec['ins'])
        active = rec['obs']['active'][:,0]
        if (active & ~inst['legal'][:,0]).any():
            raise AssertionError('Infeasible locked path')
        values = None
        if mode == 'displaced':
            blocks = (inst['centers']+53)%144
            sites = policy.reader.center[blocks]+inst['sites']-policy.reader.center[inst['centers']]
            values = policy.reader.purchase(s,blocks,inst['op'],active[:,None],sites=sites)
        elif mode == 'block_center':
            inst = dict(inst,sites=policy.reader.center[inst['centers']])
        st,_ = policy.perform(s,st,t,inst,active,ref,mode=mode,values=values)
    if not torch.equal(st['spent'],path[-1]['after']['spent']):
        raise AssertionError('Content control drifted in cost')
    return st['p']


@torch.no_grad()
def collect(deployed, images, *, scene=None):
    model,policy,dep = deployed
    ref = dep['ref']
    s = views(model,{'image':images},dep,True) if scene is None else scene
    st = start(s)
    last,(a,b) = policy(s,ref)
    first = a['after']
    rows = dict(orig=st['p'],first=first['p'],live=last['p'],spent=last['spent'],
                pregrant=a['price']['planned_permission'],grant=a['ins']['permission'][:,0])
    if getattr(policy,'reserve',False):
        rows['no_reserve'] = content_control(policy,s,st,ref,(a,b),'no_reserve')
        rows['no_reserve_free'] = policy(s,ref,mode='no_reserve')[0]['p']
        rows['held'] = a['obs']['held'][:,0]!=0
        rows['eligible_credit'] = (b['obs']['credit'][:,0]!=0)&b['obs']['active']
        rows['used_credit'] = b['obs']['used_credit'][:,0]!=0
        rows['credited_write'] = rows['used_credit']&b['decision']['approved'][:,0]
    if policy.opt['repair'].get('full_layer'):
        net,index,short = price_control(policy,s,st,ref)
        rows.update(net=net['p'],net_reads=net['spent'],
                    net_policy_change=((net['spent']>0) | (last['spent']>0)) &
                    ((net['spent']!=last['spent']) | (index!=a['ins']['index'][:,0]) |
                     (short!=a['price']['commit_one'])))
        for mode in ('displaced','block_center','compressed','unconditional','no_content'):
            rows[mode] = content_control(policy,s,st,ref,(a,b),mode)
        if not torch.equal(rows['no_content'],st['p']):
            raise AssertionError('Evidence-free output changed')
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
        if 'sites' in ins:
            rows[tag+'_refined'] = (ins['sites'][:,0]!=policy.reader.center[ins['centers'][:,0]]).any(-1)&active
            dims = valid_channels(ins['op'][:,0],obs['values'].size(-1))
            observed = obs['values'][:,0,0]-obs['values'][:,0,1]
            pred = obs['mu'][:,0,0]-obs['mu'][:,0,1]
            rows[tag+'_energy'] = torch.stack([((v.square()*dims).sum(-1)/dims.sum(-1))
                                               for v in (observed,observed-pred)],1)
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
    if 'held' in data:
        result['reserve'] = {k:[int(data[k][:,:4].sum()),int(data[k][:,4:].sum())]
                             for k in ('held','eligible_credit','used_credit','credited_write')}
        for mode in ('no_reserve','no_reserve_free'):
            result['metrics'][mode] = score(y,base,data[mode]>=tau)
            result['reserve'][mode] = score(y,data[mode]>=tau,data['live']>=tau)
    for mode in ('first','live','second_write_only','second_undo_only','a_moved','b_moved',
                 'a_no_pregrant','b_no_pregrant','myopic'):
        result['metrics'][mode] = score(y,base,data[mode]>=tau)
    if 'net' in data:
        result['net_choice'] = dict(policy_changes=int(data['net_policy_change'].sum()),
                                  read_hist=np.bincount(data['net_reads'],minlength=3).tolist())
        for mode in ('net','displaced','block_center','compressed','unconditional','no_content'):
            result['metrics'][mode] = score(y,base,data[mode]>=tau)
    for tag,before,after in [('a','orig','first'),('b','first','live')]:
        active = data[tag+'_active']
        row = dict(active=int(active.sum()),moved=int(data[tag+'_matched'].sum()),
                   shared_authority=int(data[tag+'_has_pair'].sum()),
                   shared_approved=int(data[tag+'_shared_approved'].sum()))
        if tag+'_refined' in data:
            row['refined'] = int(data[tag+'_refined'].sum())
            for name,mask in [('action_query',data[tag+'_question']<4),('reason_query',data[tag+'_question']>=4)]:
                used = mask & active
                raw,err = data[tag+'_energy'][used].astype(float).sum(0)
                row[name] = dict(n=int(used.sum()),contrast_R2=float(1-err/raw) if raw>0 else None)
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
    if 'net' in data:
        modes = ('live','orig','first','net','displaced','block_center','compressed','unconditional','myopic')
        result['paired_live_minus_control'] = paired(data['y'],{k:data[k]>=tau for k in modes},
            [prefix(f) for f in seen],5000,24251)
        result['prefix_count'] = len({prefix(f) for f in seen})
    result.update(smoke=manifest['smoke'],checkpoint=file_sha256(trial/'deployment.pth'),replayed=n)
    atomic(dest,result)
    print('ATTRIBUTION_DONE',len(seen),result['metrics']['live'],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for k in ('trial','source','dest'):
        parser.add_argument(k,type=Path)
    args = parser.parse_args()
    run(args.trial,args.source,args.dest)
