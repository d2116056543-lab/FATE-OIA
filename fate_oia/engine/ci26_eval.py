"""Every public score is on the official test split. Training-side calibration never sees test labels."""
from __future__ import annotations

import time
import math
import numpy as np
import torch
from pathlib import Path
from sklearn.metrics import average_precision_score

from fate_oia.engine.ci26_audit import replay_arms
from fate_oia.engine.ci26_base import prefix, move, truth, log, atomic, object_sha256
from fate_oia.engine.ci26_deploy import views, metrics, NAMES, device_copy
from fate_oia.models.ci26_policy import utility, start, choose
from fate_oia.models.ci26_repair import valid_channels
from fate_oia.utils.aie_joint_source import audit_links, path_effects


def arrays(data):
    return {k:(v.detach().cpu().numpy() if torch.is_tensor(v) else np.asarray(v)) for k,v in data.items()}


def save_table(path,items):
    import os
    temp = path.with_suffix('.part')
    path.parent.mkdir(parents=True,exist_ok=True)
    with temp.open('wb') as f:
        np.savez_compressed(f,**arrays(items))
    os.replace(temp,path)


def trace_table(s,trace,y,ref):
    records = dict(p0=s['p0'],locked=(s['p0']==0)|(s['p0']==1))
    for i,r in enumerate(trace):
        ins,obs,d,price = r['ins'],r['obs'],r['decision'],r['price']
        active = obs['active'][:,0]
        fields = {k:ins[k][:,0] for k in ('index','question','partner','centers','op','permission','overlap','source','score')}
        fields.update({k:d[k][:,0] for k in ('pi','approved','undo','increment','p')})
        fields.update({k:obs[k][:,0] for k in ('proposal','active')})
        fields.update({k:obs[k][:,0] for k in ('standalone','credit','used_credit','held') if k in obs})
        fields.update(price)
        fields.update(h=r['before']['h'],margin=r['before']['z']-torch.logit(s['tau']),
                      innovation_rms=obs['e'][:,0].square().mean(-1).sqrt(),
                      scale_mean=obs['sigma'][:,0].mean(-1),navigation=active & ~d['approved'][:,0].any(1)&~d['undo'][:,0],
                      charged=active.long()*30,unique=active.long()*(30-15*ins['overlap'][:,0]),
                      accepted=d['approved'][:,0].sum(-1))
        if 'sites' in ins:
            sites = ins['sites'][:,0]
            cells = (sites[...,None]+sites.new_tensor([0,-1,1,-80,80])).flatten(1)
            if ((cells//80//5*16+cells%80//5)!=ins['centers'][:,0].repeat_interleave(5,1)).any():
                raise ValueError('A refined footprint left its declared block')
            fields.update(sites=sites,footprint=cells)
            if i:
                reused = (cells[:,:,None]==records['r0_footprint'][:,None]).any(-1).sum(-1)
                fields['unique'] = active.long()*(30-3*reused)
        prev = (r['before']['p']>=s['tau']).float()
        delta = (r['after']['p']>=s['tau']).float()-prev
        terminal = (trace[-1]['after']['p']>=s['tau']).float()-prev
        fields.update(immediate=utility(delta,y,ref),terminal=utility(terminal,y,ref),
                      events=torch.stack(((delta>0)&(y>0),(delta>0)&(y==0),(delta<0)&(y>0),(delta<0)&(y==0)),2))
        for key,val in fields.items():
            records['r%d_%s'%(i,key)] = val
        unchanged = ~(d['approved'][:,0]|d['undo'][:,0,None])
        if not torch.equal(r['before']['p'][unchanged],r['after']['p'][unchanged]):
            raise AssertionError('Unauthorized output drift')
    return records


def stage_probe(policy,s,ref,stage,offset):
    # Fixed label-free probes keep incomplete heads out of best selection.
    t,name = stage
    rows = torch.arange(len(s['p0']),device=s['p0'].device)+offset
    state = start(s)
    def probe(st,step):
        menu = policy.menu(s,st,step)
        preferred = ((rows*37+step*19)%100)[:,None]
        i = ((menu['index']-preferred)%100).masked_fill(~menu['legal'],101).argmin(1)
        return choose(menu,i)
    if t:
        inst = probe(state,0)
        state,_ = policy.perform(s,state,0,inst,inst['legal'][:,0],ref)
    ins = probe(state,t)
    if name in ('warm','route'):
        ins,active,_ = policy.select(s,state,t,ref)
    else:
        active = ins['legal'][:,0]
    obs = policy.observe(s,state,t,ins,active[:,None])
    eligible = ins['permission'][:,0]&active[:,None]
    proposed = state['z']+obs['proposal'][:,0]
    crosses = ((proposed.sigmoid()>=s['tau'])!=(state['p']>=s['tau']))&eligible
    dims = valid_channels(ins['op'][:,0],obs['values'].size(-1))
    err = (obs['values'][:,0]-obs['mu'][:,0]).square().mean(1)
    out = dict(probe_index=ins['index'][:,0],probe_active=active,
               probe_mse=(err*dims).sum(1)/dims.sum(1),probe_rms=obs['e'][:,0].square().mean(-1).sqrt())
    if name!='predict':
        out.update(probe_crossings=crosses.sum(1),probe_proposal=obs['proposal'][:,0])
    if name in ('approval','warm','route'):
        d = policy.approve(s,state,t,ins,obs,ref)
        out.update(probe_approved=d['approved'][:,0].sum(1),probe_p=d['p'][:,0],probe_undo=d['undo'][:,0])
    return out


@torch.no_grad()
def evaluate(model,policy,dep,ld,root,tag,*,audit=False,probe=None):
    if ld.dataset.dataset.split!='test':
        raise RuntimeError('Only official test can be evaluated')
    dep = device_copy(dep)
    ref,tau = dep['ref'],dep['tau']
    if policy is not None:
        policy.eval()
    torch.cuda.reset_peak_memory_stats()
    result,names,timings = [],[],[]
    n_reads = [0,0,0]
    for i,cpu in enumerate(ld):
        torch.cuda.synchronize()
        start = time.perf_counter()
        batch = move(cpu)
        y = truth(batch)
        diagnostics = {}
        if probe is not None:
            s = views(model,batch,dep,True)
            z,flip,orig = s['original'],s['flip'],s['p0']
            diagnostics = stage_probe(policy,s,ref,probe,len(names))
            p,spent = orig,torch.zeros(len(orig),device=orig.device,dtype=torch.long)
            del s
        elif policy is None:
            p,z,flip = views(model,batch,dep)
            orig = p
            spent = torch.zeros(len(p),device=p.device,dtype=torch.long)
        else:
            s = views(model,batch,dep,True)
            z,flip,orig = s['original'],s['flip'],s['p0']
            if audit:
                torch.cuda.synchronize()
                policy_start = time.perf_counter()
            end,trace = policy(s,ref)
            p,spent = end['p'],end['spent']
            if not torch.equal(p[spent==0],orig[spent==0]):
                raise AssertionError('Zero read drift')
        torch.cuda.synchronize()
        timings.append(1000*(time.perf_counter()-start)/len(y))
        if not torch.isfinite(p).all():
            raise FloatingPointError('Non-finite probability')
        names += cpu['file_name']
        row = dict(y=y.bool(),p=p,b=p>=tau,orig=orig,z=z,flip=flip,spent=spent,**diagnostics)
        n_reads = [a+b for a,b in zip(n_reads,torch.bincount(spent,minlength=3).tolist())]
        if audit:
            policy_time = (time.perf_counter()-policy_start)*1000/len(y)
            records = trace_table(s,trace,y,ref)
            arms,costs,receipt = replay_arms(model,policy,s,dep,end,trace,cpu['file_name'])
            receipt['donor'] = receipt['donor']+len(names)-len(y)
            receipt['policy_ms_live'] = torch.full_like(spent,policy_time,dtype=torch.float)
            for k,v in records.items():
                if k.endswith(('_pi','_approved','_increment','_undo','_active','_unique','_navigation','_events')):
                    row[k] = v
            row.update({'arm_'+k:v for k,v in arms.items()})
            row.update({'cost_'+k:v for k,v in costs.items()})
            row.update(receipt)
            save_table(root/'audit'/('events_%04d.npz'%i),{**records,**row,'names':cpu['file_name']})
        if policy is not None and probe is None:
            del s,end,trace
        result.append(arrays(row))
        if (i+1)%50==0:
            log(root,'test_progress',tag=tag,seen=len(names),read_hist=n_reads)
    expected = [ld.dataset.dataset.samples[i].file_name for i in ld.dataset.indices]
    if names!=expected or len(names)!=len(set(names)):
        raise ValueError('Mismatched test order')
    data = {k:np.concatenate([r[k] for r in result]) for k in result[0]}
    out = metrics(data['y'],data['b'])
    out['endpoint'] = 'initial' if policy is None else ('initial_with_probe' if probe else 'complete')
    if probe:
        out['probe'] = {k:float(v.mean()) for k,v in data.items() if k.startswith('probe_') and v.ndim==1 and k!='probe_index'}
        if 'probe_p' in data:
            scores = metrics(data['y'],data['probe_p']>=tau.cpu().numpy())
            out['probe']['fixed_policy_f1'] = {k:scores[k] for k in NAMES}
    elif policy is not None:
        baseline = data['orig']>=tau.cpu().numpy()
        changed = baseline!=data['b']
        out['corrected'] = (changed&(data['b']==data['y'])).sum(0).tolist()
        out['harmed'] = (changed&(data['b']!=data['y'])).sum(0).tolist()
    for j,sl in [('Act',slice(4)),('Exp',slice(4,25))]:
        ok = data['y'][:,sl].any(0)
        if ok.any():
            out[j+'_mAP'] = float(average_precision_score(data['y'][:,sl][:,ok],data['p'][:,sl][:,ok],average='macro'))
    out.update(tag=tag,n=len(names),selection='test',read_hist=n_reads,calibration=dep['hash'],
               latency_ms_per_image_mean=float(np.mean(timings)),batch_normalized_latency_p95_ms=float(np.quantile(timings,.95)),
               peak_mib=torch.cuda.max_memory_reserved()/2**20,order_hash=object_sha256(names))
    base = root / 'test' / tag
    save_table(base.with_suffix('.npz'),dict(names=names,tau=tau,**data))
    if audit:
        out['controls'] = summarize(data,names,tau.cpu().numpy(),root,policy.opt)
    atomic(base.with_suffix('.json'),out)
    log(root,'test',**{k:v for k,v in out.items() if k not in ('TP','FP','FN','per_class','controls')})
    return out


def paired(y,preds,groups,reps,seed):
    groups,inv = np.unique(groups,return_inverse=True)
    n = len(groups)
    def table(x):
        v = np.zeros((n,50),np.float32)
        np.add.at(v,inv,np.hstack((2.*(x&y),x.astype(float)+y)))
        return v
    tables = {k:table(v) for k,v in preds.items()}
    rng = np.random.default_rng(seed)
    values = {k:[] for k in preds}
    for i in range(0,reps,64):
        w = rng.multinomial(n,np.full(n,1/n),size=min(reps-i,64)).astype(np.float32)
        for k,tab in tables.items():
            num,den = np.split(w@tab,2,axis=1)
            f = num/np.maximum(1,den)
            values[k].append(np.stack([f[:,:4].mean(1),f[:,4:].mean(1)],1))
    live = np.concatenate(values['live'])
    pvals,out = [],{}
    for k,rows in values.items():
        if k=='live':
            continue
        diff = live-np.concatenate(rows)
        out[k] = dict(interval975=np.quantile(diff,[.0125,.9875],axis=0).tolist(),holm=[None,None])
        pvals.extend(((1+int((diff[:,i]<=0).sum()))/(reps+1),k,i) for i in range(2))
    last = 0.
    for j,(p,k,i) in enumerate(sorted(pvals)):
        last = min(1.,max(last,p*(len(pvals)-j)))
        out[k]['holm'][i]=last
    return out


def donor_groups(groups,donors):
    parent = {k:k for k in groups}
    def root(k):
        while k!=parent[k]:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k
    for i,j in enumerate(donors):
        parent[root(groups[i])] = root(groups[j])
    return [root(k) for k in groups]


def conditional_report(data,tau):
    gold = data['y']
    base = data['orig']>=tau
    final = data['p']>=tau
    report = {}
    for name,mask in (('addition',~base&final),('withdrawal',base&~final)):
        ok = mask&(final==gold)
        wrong = mask&~ok
        report[name] = dict(count=mask.sum(0).tolist(),right=ok.sum(0).tolist(),wrong=wrong.sum(0).tolist(),
                            wrong_rate=[float(x/n) if n else None for x,n in zip(wrong.sum(0),mask.sum(0))])
    for t in range(2):
        k = 'r%d_'%t
        approved = data[k+'approved']
        error = (gold.astype(float)-data[k+'pi'])**2
        report[k+'accepted'] = dict(total=int(approved.sum()),by_label=approved.sum(0).tolist(),
            brier=float(error[approved].mean()) if approved.any() else None,
            navigation=int(data[k+'navigation'].sum()),rollback=int(data[k+'undo'].sum()))
    report['unique_layer_cells'] = float((data['r0_unique']+data['r1_unique']).mean())
    report['changed_second_instruction'] = int(((data['actual_second']!=data['replacement_next'])&(data['spent']==2)).sum())
    return report


def paired_proposals(data):
    mask = data['pair_eligible']
    idx = data['labels'][mask]
    if idx.size and not ((idx[:,0]>=0)&(idx[:,0]<4)&(idx[:,1]>=4)&(idx[:,1]<25)).all():
        raise ValueError('Not a cross-task pair')
    direction = 2.*np.take_along_axis(data['y'][mask],idx,1)-1.
    observed = data['pair_actual'][mask]*direction
    substitute = data['pair_control'][mask]*direction
    effect = observed-substitute
    wins = (observed>0).all(1)
    beats = (effect>0).all(1)
    return dict(eligible=int(mask.sum()),both_granted=int(data['pair_granted'][mask].sum()),
                both_approved=int(data['pair_accepted'][mask].sum()),both_point_to_truth=int(wins.sum()),
                both_beat_control=int(beats.sum()),both_conditions=int((beats&wins).sum()),
                mean_signed_advantage=effect.mean(0).tolist() if len(effect) else None,
                interpretation='preapproval directional test, not evidence of shared final decisions')


def summarize(data,names,tau,root,opt):
    arms = {k[4:]:v for k,v in data.items() if k.startswith('arm_')}
    y = data['y']
    stats = {}
    for key,p in arms.items():
        cost = data['cost_'+key]*(48 if key=='old_points' else 30)
        stats[key] = dict(**metrics(y,p>=tau),cost=float(cost.mean()),cost_p95=float(np.quantile(cost,.95)),
                          equal_cost=bool(np.array_equal(cost,data['spent']*30)))
        if 'policy_ms_'+key in data:
            ms = data['policy_ms_'+key]
            stats[key].update(policy_ms_mean=float(ms.mean()),policy_ms_p95=float(np.quantile(ms,.95)))
    keys = ['live','matched','wrong_identity','wrong_sign','wrong_content','fixed_replacement','rerouted_replacement']
    groups = [prefix(n) for n in names]
    # One predeclared source frame per cluster for the independent-link diagnostic; also report all-image coverage.
    ix = np.sort(np.unique(groups,return_index=True)[1])
    labels,source,sign,eligible = [data[k] for k in ('labels','source','sign','declared')]
    def links(subset,ids):
        return audit_links(ids,y[subset],labels[subset],np.repeat(source[subset,None],2,axis=1),sign[subset],
                           eligible[subset],{k:arms[k][subset] for k in keys})
    paired_keys = ['live','zero','static','wrong_question','wrong_content','preplanned','cross','layer','no_feedback']
    intervals = paired(y,{k:arms[k]>=tau for k in paired_keys},groups,opt['bootstrap_reps'],opt['bootstrap_seed'])
    related = donor_groups(groups,data['donor'])
    donor_report = {}
    for arm,valid in [('matched_wrong_address','donor_valid'),('matched_wrong_history','history_valid')]:
        idx = data[valid]
        block = np.asarray(related)[idx]
        proof = None
        if len(set(block))>1:
            proof = paired(y[idx],{k:arms[k][idx]>=tau for k in ('live',arm)},block,opt['bootstrap_reps'],opt['bootstrap_seed'])
        donor_report[arm] = dict(coverage=int(idx.sum()),blocks=len(set(block)),paired=proof)
    full_pair = dict(arms)
    full_pair.update(matched=arms['full_matched'],rerouted_replacement=arms['full_remove'],
                     fixed_replacement=arms['full_locked'])
    full = audit_links([groups[i] for i in ix],y[ix],labels[ix],np.repeat(source[ix,None],2,axis=1),
                       sign[ix],eligible[ix],{k:full_pair[k][ix] for k in keys})
    path = path_effects(arms['live'],arms['fixed_replacement'],arms['rerouted_replacement'])
    reverse = path_effects(arms['rerouted_replacement'],arms['reverse_locked'],arms['live'])
    save_table(root/'paths.npz',dict(**path,**{'reverse_'+k:v for k,v in reverse.items()}))
    diff = [stats['live'][k]-stats['zero'][k] for k in NAMES]
    report = dict(stats=stats,independent_prefix_links=links(ix,[groups[i] for i in ix]),
                  full_removal_with_branch_controls=full,decisions=conditional_report(data,tau),donors=donor_report,
                  all_images_descriptive=links(np.arange(len(y)),names),paired=intervals,
                  delta=diff,macro_screen=bool(min(diff[::2])>=.005 and min(diff[1::2])>=0 and
                  min(intervals['zero']['interval975'][0])>0 and y.any(0).all()),
                  target=all(stats['live'][k]>=g for k,g in zip(NAMES,opt['targets'])),
                  unique_prefixes=len(ix),test_selected=True)
    if 'pair_eligible' in data:
        report['first_proposal_diagnostic'] = paired_proposals(data)
    atomic(root/'interventions.json',report)
    return dict(target=report['target'],delta=diff,macro_screen=report['macro_screen'])
