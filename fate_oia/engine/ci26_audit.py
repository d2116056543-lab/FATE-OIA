"""Post-selection intervention paths. No gold-guided proposals or reranking."""
from __future__ import annotations

import time
from pathlib import Path
import numpy as np
import torch

from fate_oia.engine.ci26_base import atomic, prefix, remap_horizontal_flip_actions
from fate_oia.engine.ci26_deploy import deploy, metrics, NAMES
from fate_oia.models.ci26_scene import scene, start, take
from fate_oia.models.ci26_policy import choose, rank


def donor_order(counts,groups):
    ids = np.arange(len(counts))
    legal = np.zeros(len(ids),dtype=bool)
    # Disjoint pairs avoid turning a whole batch into one donor cluster.
    for i in range(len(ids)):
        if legal[i] or not counts[i]:
            continue
        for j in range(i+1,len(ids)):
            if not legal[j] and counts[j]==counts[i] and groups[i]!=groups[j]:
                ids[i],ids[j] = j,i
                legal[i] = legal[j] = True
                break
    return ids,legal
from fate_oia.utils.aie_joint_source import audit_links, path_effects


def sparse_mask(reader,pair,active,sites=None):
    points = reader.center[pair] if sites is None else sites
    cells = (points[...,None]+reader.offset).flatten(1)
    mask = torch.zeros(len(cells),3600,device=cells.device,dtype=torch.bool)
    return mask.scatter_(1,cells,True) & active[:,None]


def matched_centers(a,b):
    # Each control has the same five cells per pole in the same row and lateral third.
    ids = torch.arange(144,device=a.device)
    band = lambda z: (z//16)*3+(z%16)*3//16
    ok = (band(ids)==band(a)[...,None]) & ~((ids==torch.cat((a,b),1)[...,None]).any(1)[:,None])
    plus = ok[:,0].float().argmax(1)
    mask = ok[:,1] & (ids!=plus[:,None])
    minus = mask.float().argmax(1)
    return torch.stack((plus,minus),1),ok[:,0].any(1)&mask.any(1)


def intervene(field,mask,kind):
    neutral = field.float().mean(2,keepdim=True).to(field.dtype)
    m = mask[:,None,:,None]
    if kind=='only':
        return torch.where(m,field,neutral)
    if kind=='remove':
        return torch.where(m,neutral,field)
    raise ValueError(kind)


def full_reencode(model,s,dep,mask,kind):
    with torch.autocast('cuda',dtype=torch.bfloat16):
        reverse = mask.reshape(-1,45,80).flip(-1).flatten(1)
        ff = intervene(s['flip_field'],reverse,kind)
        flipped = model.decode_from_field({'patch_tokens_by_layer':ff},action_scale=1.,reason_scale=.6)
        flip = remap_horizontal_flip_actions(flipped['action_logits_final']).float()
        del flipped
        raw = intervene(s['raw'],mask,kind)
        model.action_evidence.ci26_trace = True
        try:
            out = model.decode_from_field({'patch_tokens_by_layer':raw},action_scale=1.,reason_scale=.6)
        finally:
            model.action_evidence.ci26_trace = False
        original = torch.cat((out['action_logits_final'],out['reason_logits_final']),1).float()
    return scene(out,deploy(original,flip,dep),dep['tau'],original,flip)


def replay_arms(model,policy,s,dep,end,trace,names=None):
    ref = dep['ref']
    a,b = trace
    active = end['spent']>0
    groups = [prefix(v) for v in names] if names is not None else list(range(len(active)))
    donors,valid_donor = donor_order(end['spent'].tolist(),groups)
    donors = torch.as_tensor(donors,device=active.device)
    valid_donor = torch.as_tensor(valid_donor,device=active.device)
    aa,bb = a['ins']['centers'][:,0],b['ins']['centers'][:,0]
    match,ok = matched_centers(aa,bb)
    def exact_points(record,blocks):
        if 'sites' in record['ins']:
            return record['ins']['sites'][:,0]
        return policy.reader.center[blocks]
    site_a,site_b = exact_points(a,aa),exact_points(b,bb)
    site_alt = policy.reader.center[match]+site_a-policy.reader.center[aa]
    m = sparse_mask(policy.reader,aa,active,site_a)
    alt = sparse_mask(policy.reader,match,active&ok,site_alt)
    if (m&alt).any() or not torch.equal(m.sum(-1)[ok],alt.sum(-1)[ok]):
        raise ValueError('Unmatched footprint')
    def locked(s2,st,t,ins,on,price):
        inst = policy.rebind(s2,st,t,trace[t]['ins'])
        return inst,trace[t]['obs']['active'][:,0]&inst['legal'][:,0],None
    def first(s2,st,t,ins,on,price):
        return (policy.rebind(s2,st,t,a['ins']),active,None) if not t else (ins,on,None)
    def content(s2,st,t,ins,on,price):
        ins,on,_ = locked(s2,st,t,ins,on,price)
        if t:
            return ins,on,None
        x = policy.reader.purchase(s2,match[:,None],ins['op'],(active&ok)[:,None],sites=site_alt[:,None])
        return ins,on,x
    def wrong(s2,st,t,ins,on,price):
        menu = policy.menu(s2,st,t)
        target = (trace[t]['ins']['question'][:,0]+1)%25
        options = menu['legal']&(menu['question']==target[:,None])
        pick = options.float().argmax(1)
        return choose(menu,pick),on&options.any(1),None
    def swap_address(s2,st,t,ins,on,price):
        original = trace[t]['ins']
        choice = dict(original,centers=original['centers'][donors])
        if 'sites' in original:
            choice.update(sites=original['sites'][donors])
        bound = policy.rebind(s2,st,t,choice)
        return bound,trace[t]['obs']['active'][:,0]&bound['legal'][:,0],None
    def swap_history(s2,st,t,ins,on,price):
        if not t:
            return first(s2,st,t,ins,on,price)
        from fate_oia.models.ci26_reserve import control_state
        mixed = control_state(dict(st,h=st['h'][donors]),'wrong_feedback',donors)
        new,go,_ = policy.select(s2,mixed,t,ref,force=end['spent']>1)
        return policy.rebind(s2,st,t,new),go,None
    result = {'live':end['p'],'zero':s['p0'],'one':a['after']['p']}
    costs = {'live':end['spent'],'zero':end['spent']*0,'one':active.long()}
    elapsed = {}
    def add(key,source=s,**kw):
        torch.cuda.synchronize()
        begin = time.perf_counter()
        state,path = policy(source,ref,**kw)
        torch.cuda.synchronize()
        elapsed['policy_ms_'+key] = torch.full_like(active,(time.perf_counter()-begin)*1000/len(active),dtype=torch.float)
        result[key],costs[key] = state['p'],state['spent']
        return path
    for mode in ('wrong_identity','wrong_sign','static','diverse','sensitivity','risk_only'):
        add(mode,mode=mode,counts=end['spent'])
    for mode in ('preplanned','no_feedback','wrong_feedback'):
        add(mode,mode=mode,override=first,counts=end['spent'])
        add(mode+'_free',mode=mode,override=first)
    for mode in ('mean','old_points','no_anchor','unconditional','no_content','joint_approval','state_only'):
        add(mode,mode=mode,override=locked,counts=end['spent'])
    add('state_only_free',mode='state_only')
    add('fixed_stop',mode='fixed_stop')
    add('one_free',budget=1,mode='myopic' if 'repair' in policy.opt else 'live')
    if policy.opt.get('repair',{}).get('label_prior'):
        for mode in ('no_label_prior','wrong_label_prior','no_explicit_hint'):
            add(mode,mode=mode,counts=end['spent'])
        def centered(s2,st,t,ins,on,price):
            fixed = trace[t]['ins']
            block = dict(fixed,sites=policy.reader.center[fixed['centers']])
            bound = policy.rebind(s2,st,t,block)
            return bound,trace[t]['obs']['active'][:,0]&bound['legal'][:,0],None
        add('block_center',override=centered,counts=end['spent'])
    if policy.opt.get('repair',{}).get('full_layer'):
        add('compressed',mode='compressed',override=locked,counts=end['spent'])
    add('wrong_question',override=wrong,counts=end['spent'])
    add('matched_wrong_address',override=swap_address,counts=end['spent'])
    add('matched_wrong_history',override=swap_history,counts=end['spent'],
        mode='no_reserve' if getattr(policy,'reserve',False) else 'live')
    if getattr(policy,'reserve',False):
        add('no_reserve',mode='no_reserve',override=locked,counts=end['spent'])
        add('no_reserve_free',mode='no_reserve')
    donor_valid = valid_donor & (costs['matched_wrong_address']==end['spent'])
    donor_valid &= (aa!=aa[donors]).any(1)
    wrong_path = add('wrong_content',override=content,counts=end['spent'])
    # Compare the operators at exactly the same addresses, permissions and number of reads.
    for key,op in [('layer',0),('cross',1)]:
        def change(s2,st,t,ins,on,price):
            inst,act,_ = locked(s2,st,t,ins,on,price)
            inst = policy.rebind(s2,st,t,dict(inst,op=torch.full_like(inst['op'],op)))
            return inst,act&inst['legal'][:,0],None
        add(key,override=change,counts=end['spent'])
    removed = dict(s,detail=intervene(s['detail'],m,'remove'))
    add('fixed_replacement',removed,override=locked)
    altered = add('rerouted_replacement',removed,override=first)
    reverse_b = altered[1]
    def reverse(s2,st,t,ins,on,price):
        if not t:
            return a['ins'],active,None
        inst = policy.rebind(s2,st,t,reverse_b['ins'])
        return inst,reverse_b['obs']['active'][:,0]&inst['legal'][:,0],None
    add('reverse_locked',override=reverse)
    add('matched',dict(s,detail=intervene(s['detail'],alt,'remove')),override=first)
    add('only',dict(s,detail=intervene(s['detail'],m,'only')),override=first)
    add('remove_second',dict(s,detail=intervene(s['detail'],sparse_mask(policy.reader,bb,end['spent']>1,site_b),'remove')),override=locked)
    if active.any():
        for key,mask,kind in [('full_remove',m,'remove'),('full_only',m,'only'),('full_matched',alt,'remove')]:
            modified = full_reencode(model,s,dep,mask,kind)
            add(key,modified)
            result[key] = torch.where(active[:,None],result[key],s['p0'])
            costs[key] = costs[key]*active.long()
            if key=='full_remove':
                add('full_locked',modified,override=locked)
                result['full_locked'] = torch.where(active[:,None],result['full_locked'],s['p0'])
            del modified
    else:
        for key in ('full_remove','full_only','full_matched','full_locked'):
            result[key],costs[key] = s['p0'],end['spent']*0
            elapsed['policy_ms_'+key] = torch.full_like(active,0.,dtype=torch.float)
    # Dense comparator really buys every legal candidate, never uses the targets.
    st = start(s)
    total = st['spent'].clone()
    torch.cuda.synchronize()
    dense_begin = time.perf_counter()
    for t in (0,1):
        menu = policy.menu(s,st,t)
        legal = menu['legal']
        obs = policy.observe(s,st,t,menu,legal)
        d = policy.approve(s,st,t,menu,obs,ref)
        pick,_ = rank(d['terminal_gain'],legal,0.,ref['priority'],force=True)
        st = policy.advance(st,choose(menu,pick),choose(obs,pick),choose({k:v for k,v in d.items() if k!='risk_support'},pick))
        total += legal.sum(1)
    result['dense'],costs['dense'] = st['p'],total
    torch.cuda.synchronize()
    elapsed['policy_ms_dense'] = torch.full_like(active,(time.perf_counter()-dense_begin)*1000/len(active),dtype=torch.float)
    # A shared link requires a primary and secondary from one instruction, before perturbing anything.
    primary = a['ins']['question'][:,0]
    secondary = a['ins']['partner'][:,0]
    pair = torch.stack((torch.minimum(primary,secondary),torch.maximum(primary,secondary)),1)
    delta = a['decision']['increment'][:,0]
    sign = delta.gather(1,pair.clamp_min(0)).sign().long()
    declared = active&ok&(secondary>=0)&(sign!=0).all(1)&~b['decision']['undo'][:,0]
    receipt = dict(labels=pair,sign=sign,declared=declared,match=match,matched_ok=ok,donor=donors,
                   donor_valid=donor_valid,history_valid=valid_donor&(end['spent']==2),
                   actual_second=b['ins']['index'][:,0],**elapsed,
                   replacement_next=reverse_b['ins']['index'][:,0],source=a['ins']['index'][:,0],
                   first_cells=aa,second_cells=bb,first_sites=site_a,second_sites=site_b,matched_sites=site_alt)
    if 'repair' in policy.opt:
        # Eligibility is decided before either proposal is inspected. This is not a dual-write claim.
        pair_ids = pair.clamp_min(0)
        price = a['price']
        both = price['planned_permission'].gather(1,pair_ids).all(1)
        receipt.update(pair_eligible=active&ok&(secondary>=0)&both,
                       pair_granted=a['ins']['permission'][:,0].gather(1,pair_ids).all(1),
                       pair_accepted=a['decision']['approved'][:,0].gather(1,pair_ids).all(1))
        for name,record in [('actual',a),('control',wrong_path[0])]:
            # Reuse only the same paid vectors. Removing the pre-grant mask is diagnostic, not a new write.
            planned = dict(record['ins'],permission=price['planned_permission'][:,None])
            shift,_ = policy.steps[0].proposal(record['obs']['e'],planned)
            receipt['pair_'+name] = shift[:,0].gather(1,pair_ids)
        receipt['pair_eligible'] &= ((s['p0']>0)&(s['p0']<1)).gather(1,pair_ids).all(1)
    return result,costs,receipt
