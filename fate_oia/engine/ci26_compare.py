"""Post-fit paired hurdle, policy and counterfactual audit; no test-dependent policy action."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import torch

from fate_oia.engine.ci26_base import atomic,file_sha256,loader,replay,truth,prefix
from fate_oia.engine.ci26_bench import setup
from fate_oia.engine.ci26_deploy import views,metrics,NAMES
from fate_oia.engine.ci26_infer import restore
from fate_oia.engine.ci26_funnel import hurdles, summarize as summarize_funnel
from fate_oia.engine.ci26_probe import counts
from fate_oia.models.ci26_policy import start,margin


def score(y,base,pred):
    change = pred!=base
    result = metrics(y,pred)
    return dict(corrected=counts(change&(pred==y)),harmed=counts(change&(pred!=y)),
                **{k:result[k] for k in NAMES})


def approval_audit(data,cut):
    y = data['y']
    base = data['orig']>=cut
    first = data['first']>=cut
    blind = data['first_blind']>=cut
    cross = data['paid_cross']
    a,b = first!=base,blind!=base
    if ((a|b)&~cross).any():
        raise ValueError('Control changed an unreachable first-read bit')
    result = dict(factual=score(y,base,first),prior_only=score(y,base,blind),change_due_to_update=score(y,blind,first))
    for name,mask in [('offered',cross),('both_accept',a&b),('added_by_update',a&~b),
                      ('vetoed_by_update',~a&b),('neither_accepts',cross&~a&~b)]:
        result[name] = dict(would_correct=counts(mask&(base!=y)),would_harm=counts(mask&(base==y)))
    for task,sl in [('action',slice(4)),('reason',slice(4,25))]:
        m = cross[:,sl]
        delta = (data['risk'][:,sl]-y[:,sl])**2-(data['paid_posterior'][:,sl]-y[:,sl])**2
        result[task+'_brier_gain_on_offers'] = float(delta[m].mean()) if m.any() else None
    return result


def paid_assessment(policy,s,st,ref,a):
    original = a['decision']
    blind = policy.approve(s,st,0,a['ins'],a['obs'],ref,mode='blind_approval')
    offered = a['obs']['proposal'][:,0]
    cross = ((st['z']+offered).sigmoid()>=s['tau'])!=(st['p']>=s['tau'])
    supported = original['risk_support'] & a['ins']['permission'][:,0] & a['obs']['active']
    if not torch.equal(blind['risk_support'],original['risk_support']):
        raise AssertionError('Changed approval support')
    return dict(first_blind=blind['p'][:,0],paid_cross=cross&supported&(offered!=0),
                paid_posterior=original['pi'][:,0])


def reserve_paths(policy,s,ref,a,b):
    # Pick a second instruction without seeing the response. Execution may still use the
    # actual first observation of this image. This separates planning from accumulation.
    st = a['after']
    funded = b['obs']['active'][:,0]
    plan = dict(start(s),spent=st['spent'],used=st['used'],op=st['op'])
    ins,_,_ = policy.select(s,plan,1,ref,force=funded)
    ins = policy.rebind(s,st,1,ins)
    if (funded&~ins['legal'][:,0]).any():
        raise ValueError('Unpayable preplanned observation')
    ready,_ = policy.perform(s,st,1,ins,funded,ref)
    off,_ = policy.perform(s,st,1,ins,funded,ref,mode='no_reserve')
    if not torch.equal(ready['spent'],b['after']['spent']) or not torch.equal(ready['spent'],off['spent']):
        raise ValueError('Read budget mismatch')
    held = st['reserve']!=0
    carried = held & funded[:,None]
    planned = carried & b['price']['planned_permission']
    granted = planned & b['ins']['permission'][:,0]
    disjoint = granted & (b['ins']['overlap']==0)
    if not torch.equal(disjoint, (b['obs']['credit'][:,0]!=0)&funded[:,None]):
        raise AssertionError('Reserve eligibility has an unobserved filter')
    used = b['obs']['used_credit'][:,0]!=0
    def cross(d):
        return ((st['z']+d[:,0]).sigmoid()>=s['tau'])!=(st['p']>=s['tau'])
    extra = used & cross(b['obs']['proposal']) & ~cross(b['obs']['standalone'])
    return dict(preplanned_keep=ready['p'],preplanned_off=off['p'],held_paid=carried,held_planned=planned,
                held_granted=granted,extra_cross=extra,extra_approved=extra&b['decision']['approved'][:,0],
                held_committed=held&a['price']['commit_one'][:,None])


def reserve_report(data,tau):
    if not np.array_equal(data['ctrl_preplanned'],data['preplanned_off']):
        raise ValueError('Independent preplanned replays disagree')
    y = data['y']
    wrong = (data['orig']>=tau)!=y
    funnel = {}
    previous = None
    for name in ('held','held_paid','held_planned','held_granted','eligible_credit',
                 'used_credit','extra_cross','extra_approved'):
        m = data[name]
        if previous is not None and (m&~previous).any():
            raise ValueError('Non-nested eligibility: '+name)
        funnel[name] = dict(bits=counts(m),wrong=counts(m&wrong),images=int(m.any(1).sum()))
        previous = m
    def delta(left,right):
        return score(y,data[right]>=tau,data[left]>=tau)
    return dict(funnel=funnel,held_on_one_commit=counts(data['held_committed']),
                feedback_with_reserve=delta('live','preplanned_keep'),
                feedback_without_reserve=delta('no_reserve','preplanned_off'),
                reserve_on_preplanned=delta('preplanned_keep','preplanned_off'),
                reserve_on_live=delta('live','no_reserve'))


@torch.no_grad()
def batch_stats(deployed,images,*,scene=None):
    model,policy,dep = deployed
    ref = dep['ref']
    s = views(model,{'image':images},dep,True) if scene is None else scene
    st = start(s)
    cut = s['tau']
    base = st['p']>=cut
    live,path = policy(s,ref)
    a,b = path
    first = a['after']
    menu = policy.menu(s,st,0)
    price = policy.price(s,st,0,menu,ref)
    obs = policy.observe(s,st,0,menu,menu['legal'])
    raw = policy.approve(s,st,0,menu,obs,ref)
    granted = dict(menu,permission=menu['permission']&price['grant'])
    allowed = policy.approve(s,st,0,granted,obs,ref)
    crosses = (((st['z'][:,None]+obs['proposal']).sigmoid()>=cut)!=base[:,None]) & (obs['proposal']!=0)
    near = (margin(s,st).abs()<=1.50001) & (st['p']>0)&(st['p']<1)
    selected = a['ins']['permission'][:,0] & a['obs']['active']
    rows = dict(orig=s['p0'],live=live['p'],first=first['p'],spent=live['spent'],risk=price['p'][:,0],
        near=near,menu_cross=crosses.any(1),menu_approved=raw['approved'].any(1),
        menu_granted=allowed['approved'].any(1),selected=selected,committed=a['price']['commit_one'],
        proposed=a['obs']['proposal'][:,0],first_approved=a['decision']['approved'][:,0],
        second_approved=b['decision']['approved'][:,0],rollback=b['decision']['undo'][:,0])
    rows.update(paid_assessment(policy,s,st,ref,a))
    rows.update(hurdles(base,near,crosses,menu['permission'],raw,allowed,first['p']>=cut,live['p']>=cut,ref))
    if getattr(policy,'reserve',False):
        rows.update(reserve_paths(policy,s,ref,a,b))
    def lock_first(s2,state,t,ins,on,price):
        return (a['ins'],a['obs']['active'][:,0],None) if not t else (ins,on,None)
    def lock_both(s2,state,t,ins,on,price):
        fixed = policy.rebind(s2,state,t,path[t]['ins'])
        return fixed,path[t]['obs']['active'][:,0]&fixed['legal'][:,0],None
    for mode in ('preplanned','no_feedback','wrong_feedback','no_content','state_only','risk_only','wrong_sign','random_address'):
        override = lock_first if mode in ('preplanned','no_feedback','wrong_feedback') else None
        if mode in ('no_content','state_only'):
            override = lock_both
        end,seq = policy(s,ref,mode=mode,counts=live['spent'],override=override)
        rows['ctrl_'+mode] = end['p']
        rows['matched_'+mode] = end['spent']==live['spent']
        if override is lock_first:
            rows['changed_'+mode] = (live['spent']==2)&((seq[1]['ins']['index']!=b['ins']['index']).any(1)
                |(seq[1]['ins']['centers']!=b['ins']['centers']).any((1,2)))
    if not torch.equal(rows['ctrl_no_content'],s['p0']):
        raise AssertionError('Zero evidence changed the output')
    return {k:v.cpu().numpy() for k,v in rows.items()}


def run(trial,source,dest,*,combined=False,previous=None):
    if dest.exists() or any(path.resolve() in dest.resolve().parents for path in (trial,source)):
        raise ValueError('Use a fresh report outside each run')
    manifest = json.loads((trial/'manifest.json').read_bytes())
    if file_sha256(source/'best_base.pth')!=manifest['reader_reference']['base_sha']:
        raise ValueError('Wrong paired reference')
    cfg,_,test,_,_ = setup(replay.load_config('configs/vetra_ci26.yaml'))
    deployed = restore(trial/'deployment.pth')
    old = None
    if previous is not None:
        from fate_oia.engine.ci26_base import load,digest_state
        from fate_oia.models.ci26_repair import build_policy
        if not combined or previous.resolve() in dest.resolve().parents:
            raise ValueError('Use joint mode and a separate output')
        prior = json.loads((previous/'manifest.json').read_bytes())
        for key in ('reader_reference','seed','smoke','batch','split_sha'):
            if prior[key]!=manifest[key]:
                raise ValueError('Unmatched previous trial: '+key)
        if json.loads((previous/'reader_split.json').read_bytes())['names']!=json.loads((trial/'reader_split.json').read_bytes())['names']:
            raise ValueError('Different reader image lists')
        pkg = load(previous/'deployment.pth')
        live_pkg = load(trial/'deployment.pth')
        if (pkg['identity']!=prior['identity'] or live_pkg['identity']!=manifest['identity']
                or pkg['dep']['hash']!=live_pkg['dep']['hash'] or digest_state(pkg['model'])!=digest_state(live_pkg['model'])):
            raise ValueError('Unmatched frozen parameters or decoder')
        old = build_policy(deployed[0].foundation.predicate_head.names,pkg['cfg'],pkg['opt']).cuda()
        old.load_state_dict(pkg['policy'],strict=True)
        old.eval().requires_grad_(False)
        del pkg,live_pkg
    rows,seen = [],[]
    for i,cpu in enumerate(loader(test,list(range(len(test))),cfg,15,6,20260806)):
        if combined:
            from fate_oia.engine.ci26_attribution import collect
            with torch.no_grad():
                scene = views(deployed[0],{'image':cpu['image'].cuda()},deployed[2],True)
                row = batch_stats(deployed,None,scene=scene)
                detail = collect(deployed,None,scene=scene)
                for k in row.keys() & detail.keys():
                    if not np.array_equal(row[k],detail[k]):
                        raise ValueError('Two audit paths disagree: '+k)
                row.update(detail)
                if old is not None:
                    prev,previous_path = old(scene,deployed[2]['ref'])
                    row['previous'] = prev['p'].cpu().numpy()
                    row['previous_reads'] = prev['spent'].cpu().numpy()
                    a = previous_path[0]
                    assessment = paid_assessment(old,scene,start(scene),deployed[2]['ref'],a)
                    assessment.update(first=a['after']['p'],risk=a['price']['pre_risk'])
                    row.update({'prior_trial_'+k:v.cpu().numpy() for k,v in assessment.items()})
                    del prev,previous_path,a,assessment
                del scene,detail
        else:
            row = batch_stats(deployed,cpu['image'].cuda())
        row['y'] = truth(cpu).bool().numpy()
        rows.append(row)
        seen.extend(cpu['file_name'])
        if (i+1)%50==0:
            print('PAIRED_CHECK',len(seen),flush=True)
    data = {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    tau = deployed[2]['tau'].cpu().numpy()
    y,base = data['y'],data['orig']>=tau
    with np.load(source/'test/audit_best.npz',allow_pickle=False) as d:
        if not all(np.array_equal(d[k],v) for k,v in [('orig',data['orig']),('y',y),('tau',tau),('names',seen)]):
            raise ValueError('Reference predictions, labels or order differ')
        data['v8'] = d['p']
    with np.load(trial/'test/audit_best.npz',allow_pickle=False) as d:
        n = len(d['names'])
        if not all(np.array_equal(d[k],v[:n]) for k,v in [('p',data['live']),('spent',data['spent']),('names',seen)]):
            raise ValueError('Export is not reproducible')
    result = dict(rows=len(y),replayed=n,smoke=manifest['smoke'],source=manifest['reader_reference'],
                  model=file_sha256(trial/'deployment.pth'),read_hist=np.bincount(data['spent'],minlength=3).tolist(),
                  committed=int(data['committed'].sum()),rollback=int(data['rollback'].sum()),metrics={},coverage={})
    result['assessment'] = approval_audit(data,tau)
    result['directional_funnel'] = summarize_funnel(data,tau)
    if combined:
        from fate_oia.engine.ci26_attribution import report
        from fate_oia.engine.ci26_eval import paired
        if len(seen)!=4572 or len(set(seen))!=4572:
            raise ValueError('Expected 4572 distinct test images')
        result['attribution'] = report(data,tau)
        modes = ['live','orig','first','myopic','displaced','unconditional','block_center','compressed',
                 'ctrl_preplanned','ctrl_wrong_feedback','ctrl_state_only','ctrl_wrong_sign']
        modes.extend(k for k in ('no_reserve','no_reserve_free') if k in data)
        if 'preplanned_keep' in data:
            result['reserve_paths'] = reserve_report(data,tau)
            modes.append('preplanned_keep')
        if old is not None:
            with np.load(previous/'test/audit_best.npz',allow_pickle=False) as d:
                k = len(d['names'])
                if not all(np.array_equal(d[a],v[:k]) for a,v in [('p',data['previous']),('spent',data['previous_reads']),('names',seen)]):
                    raise ValueError('Old endpoint changed')
            modes.append('previous')
            result['previous'] = dict(model=file_sha256(previous/'deployment.pth'),replayed=k,
                score=score(y,base,data['previous']>=tau),reads=int(data['previous_reads'].sum()))
            before = {k[len('prior_trial_'):]:v for k,v in data.items() if k.startswith('prior_trial_')}
            result['previous']['assessment'] = approval_audit(dict(before,y=y,orig=data['orig']),tau)
            result['previous']['first_probability_differences'] = int((data['first']!=before['first']).sum())
        groups = [prefix(f) for f in seen]
        result['prefix_count'] = len(set(groups))
        result['paired_live_minus_control'] = paired(y,{k:data[k]>=tau for k in modes},groups,5000,24251)
        result['first_assessment_interval'] = paired(y,dict(live=data['first']>=tau,
            prior_only=data['first_blind']>=tau),groups,5000,24251)
    for k in ['orig','v8','first','live']+[name for name in data if name.startswith('ctrl_')]:
        row = score(y,base,data[k]>=tau)
        row['different_bits_from_live'] = counts((data[k]>=tau)!=(data['live']>=tau))
        if k.startswith('ctrl_'):
            row['matched'] = int(data['matched_'+k[5:]].sum())
            if 'changed_'+k[5:] in data:
                row['different_address'] = int(data['changed_'+k[5:]].sum())
        result['metrics'][k] = row
    errors = y!=base
    for key in ('near','menu_cross','menu_approved','menu_granted','selected','first_approved','second_approved'):
        mask = data[key]&data['near']
        result['coverage'][key] = dict(total=counts(mask),errors=counts(mask&errors),
            ideal_correct_only=score(y,base,base^(mask&errors)))
    for group,sl in [('action',slice(4)),('reason',slice(4,25))]:
        near = data['near'][:,sl]
        risk = np.abs(data['risk'][:,sl]-base[:,sl])
        result[group] = dict(actual=float(errors[:,sl][near].mean()),estimated=float(risk[near].mean()),
                             brier=float(np.square(risk-errors[:,sl])[near].mean()))
    atomic(dest,result)
    print('PAIRED_DONE',result['read_hist'],result['metrics']['live'],flush=True)


if __name__=='__main__':
    args=argparse.ArgumentParser()
    for field in ('trial','source','dest'):
        args.add_argument(field,type=Path)
    args.add_argument('--combined',action='store_true')
    args.add_argument('--previous',type=Path)
    options=args.parse_args()
    run(options.trial,options.source,options.dest,combined=options.combined,previous=options.previous)
