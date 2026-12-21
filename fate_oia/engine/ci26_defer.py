"""Leave the second decision open. No label, threshold change or compulsory purchase."""
import argparse
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from fate_oia.engine.ci26_base import atomic, file_sha256, loader, prefix, replay, truth
from fate_oia.engine.ci26_bench import setup
from fate_oia.engine.ci26_compare import score, reserve_paths
from fate_oia.engine.ci26_deploy import views
from fate_oia.engine.ci26_eval import paired
from fate_oia.engine.ci26_infer import restore
from fate_oia.models.ci26_policy import choose, take, rank
from fate_oia.models.ci26_reserve import available


def decide(policy,s,ref,first):
    st = first['after']
    inst,go,price = policy.select(s,st,1,ref)
    end,b = policy.perform(s,st,1,inst,go,ref)
    b['price'] = price
    if not torch.equal(end['spent'],st['spent']+go.long()) or (go & (st['spent']!=1)).any():
        raise AssertionError('Second read does not follow a paid first observation')
    return end,b


def conditional_recheck(policy,s,ref,first):
    # Reopen only for a previous weak vote, and only on a separately authorized,
    # non-overlapping second purchase with positive net utility for that task.
    st = first['after']
    menu = policy.menu(s,st,1)
    price = policy.price(s,st,1,menu,ref)
    menu['permission'] = menu['permission'] & price['grant']
    credit = available(st,menu)!=0
    eligible = credit.any(-1)
    tasks = torch.stack((credit[...,:4].any(-1),credit[...,4:].any(-1)),-1)
    gain = price['one_gain'] * tasks.repeat_interleave(2,-1)
    # Existing edits can trigger an all-task undo. Do not price this path as a single task.
    clean = ((st['p']>=s['tau'])==(s['p0']>=s['tau'])).all(-1)
    valid = eligible & clean[:,None] & first['price']['commit_one'][:,None]
    i,go = rank(gain,valid,policy.opt['cost_per_read'],ref['priority'])
    inst = choose(menu,i)
    inst['permission'] = take(credit,i[:,None])
    end,log = policy.perform(s,st,1,inst,go,ref)
    if (go&~(log['obs']['credit'][:,0]!=0).any(-1)).any():
        raise AssertionError('Recheck lacks a valid first observation')
    return end,log,eligible.any(-1)


@torch.no_grad()
def intervene(policy,s,ref):
    live,(a,b0) = policy(s,ref)
    st = a['after']
    opened,b = decide(policy,s,ref,a)
    go = b['obs']['active'][:,0]
    original = b0['obs']['active'][:,0]
    extra = go & ~original
    if not torch.equal(original,go & ~a['price']['commit_one']):
        raise AssertionError('Only the precommitment may change')
    if not torch.equal(live['p'][~extra],opened['p'][~extra]):
        raise AssertionError('Unaffected rows moved')
    hold = (st['reserve']!=0).any(-1)
    locked = policy.perform(s,st,1,b['ins'],go,ref,mode='no_reserve')[0]
    audits = reserve_paths(policy,s,ref,a,b)
    check,r,eligible = conditional_recheck(policy,s,ref,a)
    paid = r['obs']['active'][:,0]
    clean_r = policy.perform(s,st,1,r['ins'],paid,ref,mode='no_reserve')[0]
    select = paid & a['price']['commit_one']
    def where(mask,p):
        return torch.where(mask[:,None],p,live['p'])
    # Decompose why the first router selected one rather than a conditional plan.
    p = a['price']
    gain = take(p['conditional_gain'],a['ins']['index'][:,0])
    single = take(p['one_gain'],a['ins']['index'][:,0])
    uplift = ((gain-single)*ref['priority']).sum(-1)
    safe = (gain>=0).all(-1)&(gain[...,::2]>0).any(-1)
    return dict(orig=s['p0'],live=live['p'],first=st['p'],opened=opened['p'],
        preplan=audits['preplanned_keep'],without=locked['p'],held_only=where(extra&hold,opened['p']),
        recheck=where(select,check['p']),recheck_off=where(select,clean_r['p']),
        first_paid=st['spent']==1,original=original,more=go,extra=extra,held=hold,
        eligible=eligible,paid_recheck=select,committed=a['price']['commit_one'],safe=safe,uplift=uplift,
        used=(b['obs']['used_credit'][:,0]!=0).any(-1),approved=audits['extra_approved'].any(-1),
        check_used=(r['obs']['used_credit'][:,0]!=0).any(-1)&select)


def summarize(data,tau,names):
    y = data['y']
    records = {}
    for group,mask in [('all_first',data['first_paid']),('committed',data['committed']),('held',data['held'])]:
        records[group] = {k:int((mask&data[k]).sum()) for k in ('first_paid','original','more','extra','held',
            'eligible','used','approved','paid_recheck','check_used','safe')}
        records[group]['positive_uplift_before_fee'] = int((mask&(data['uplift']>0)).sum())
        records[group]['positive_and_safe'] = int((mask&(data['uplift']>0)&data['safe']).sum())
    fields = ('orig','first','live','opened','held_only','preplan','without','recheck','recheck_off')
    pred = {k:data[k]>=tau for k in fields}
    metrics = {k:score(y,pred['live'],v) for k,v in pred.items()}
    groups = [prefix(n) for n in names]
    effects = {}
    for k,arms in [('opened',('live','preplan','without')),('recheck',('live','recheck_off'))]:
        comparisons = {z:pred[z] for z in arms}
        comparisons['deployed'] = comparisons.pop('live')
        effects[k] = paired(y,dict(live=pred[k],**comparisons),groups,5000,24251)
    return dict(rows=len(y),funnel=records,vs_deployed=metrics,paired=effects,
        credit_gain=score(y,pred['without'],pred['opened']),feedback_gain=score(y,pred['preplan'],pred['opened']),
        recheck_credit_gain=score(y,pred['recheck_off'],pred['recheck']),
        scope='Frozen same first observation. Extra reads charged; preplan and without match opened cost. '
              'Recheck only reopens eligible committed rows without previous edits. Test-selected development.')


def run(root,source,dest):
    if dest.exists() or any(r.resolve() in dest.resolve().parents for r in (root,source)):
        raise ValueError('Preserve all prior artifacts')
    cfg,_,test,_,_ = setup(replay.load_config('configs/vetra_ci26.yaml'))
    model,pol,dep = restore(root/'deployment.pth')
    if not pol.reserve or not pol.navigation_ready.item():
        raise ValueError('Requires a trained two-step reserve policy')
    batches,names = [],[]
    for i,cpu in enumerate(loader(test,list(range(len(test))),cfg,15,3,20260806)):
        s = views(model,dict(image=cpu['image'].cuda()),dep,True)
        row = intervene(pol,s,dep['ref'])
        row['y'] = truth(cpu).bool()
        batches.append({k:v.cpu().numpy() for k,v in row.items()})
        names.extend(cpu['file_name'])
        del s,row
        if (i+1)%50==0:
            print('DEFER',len(names),flush=True)
    data = {k:np.concatenate([r[k] for r in batches]) for k in batches[0]}
    tau = dep['tau'].cpu().numpy()
    if len(names)!=4572 or len(set(names))!=4572:
        raise ValueError('Incomplete paired evaluation')
    with np.load(source/'test/audit_best.npz',allow_pickle=False) as d:
        for k,z in [('orig',data['orig']),('y',data['y']),('names',names),('tau',tau)]:
            if not np.array_equal(d[k],z):
                raise ValueError('Reference differs: '+k)
    with np.load(root/'test/audit_best.npz',allow_pickle=False) as d:
        n = len(d['names'])
        if not np.array_equal(d['p'],data['live'][:n]) or not np.array_equal(d['names'],names[:n]):
            raise ValueError('Deployed endpoint mismatch')
    with threadpool_limits(limits=1):
        report = summarize(data,tau,names)
    report.update(model=file_sha256(root/'deployment.pth'),replayed=n)
    atomic(dest,report)
    print('DEFER_DONE',report['funnel'],report['vs_deployed']['opened'],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for name in ('root','source','dest'):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    run(args.root,args.source,args.dest)
