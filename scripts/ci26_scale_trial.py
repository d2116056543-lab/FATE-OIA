"""Fit a focal bipolar writer, infer the slope on distinct sources, validate separately."""
import argparse
import random
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from ci26_cut_guard import fold_ids
from ci26_locus_trial import conditional_rank, shift, stream, two_reads
from ci26_pair_license import ask, crossed, edit, fit
from ci26_transport import snapshot
from fate_oia.engine.ci26_base import atomic, file_sha256, prefix
from fate_oia.engine.ci26_deploy import NAMES, metrics
from fate_oia.engine.ci26_eval import paired
from fate_oia.engine.ci26_learn import balanced, reader_splits


def train_head(data,lr):
    w = torch.nn.Parameter(torch.zeros(25,1152,device='cuda'))
    opt = torch.optim.AdamW([w],lr=lr,weight_decay=.01)
    trace = []
    for x,names in data:
        src = torch.tensor(np.unique([prefix(v) for v in names],return_inverse=True)[1],device='cuda')
        opt.zero_grad(set_to_none=True)
        d = shift(w,x['primary'],'contrast')
        loss,_ = conditional_rank(d,x['y'],x['m'],src)
        loss = loss+.1*balanced(d.square(),torch.ones_like(d))
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_([w],1.,error_if_nonfinite=True)
        trace.append([loss.item(),norm.item()])
        opt.step()
    return w.detach(),trace


@torch.no_grad()
def observe(w,data,tau):
    rows,names = [],[]
    for x,ids in data:
        rows.append({k:v.double().cpu().numpy() for k,v in dict(p=x['p'],z=x['z'],y=x['y'],
                    live=shift(w,x['primary'],'contrast'),sham=shift(w,x['sham'],'contrast'),
                    budget=two_reads(x['m'])).items()})
        names.extend(ids)
    t = {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    t['m'] = t['z']-np.log(tau/(1-tau))
    t['y'] = t['y'].astype(bool)
    t['budget'] = t['budget'].astype(bool)
    t['names'] = names
    t['sources'] = np.array([prefix(v) for v in names])
    if not np.array_equal(t['p']>=tau,t['m']>=0):
        raise AssertionError('Deployment and margin decisions disagree')
    return t


def license_rule(t):
    m,d,y,g = (t[k] for k in ('m','live','y','sources'))
    full = fit(m,d,y,g)
    f = fold_ids(g)
    oof = np.zeros_like(d)
    folds = []
    for j in np.unique(f):
        keep = f!=j
        rule = fit(m[keep],d[keep],y[keep],g[keep])
        oof[~keep] = edit(d[~keep],rule['scale'])
        folds.append(rule['task'].tolist())
    prices = crossed(m,oof,y)
    return full['scale'],prices,dict(**{k:v.tolist() for k,v in full.items()},folds=folds,prices=prices.tolist())


def evaluate(t,scale,prices,seed):
    m,y,d,sham,mask = (t[k] for k in ('m','y','live','sham','budget'))
    request = ask(m,prices)
    locked = (t['p']==0)|(t['p']==1)
    arms = dict(no_read=np.zeros_like(m),unscaled=d*mask,unscaled_sham=sham*mask,
                scaled=edit(d,scale)*mask,scaled_sham=edit(sham,scale)*mask,
                licensed=edit(d,scale)*request,licensed_sham=edit(sham,scale)*request)
    base = m>=0
    pred,summary = {},{}
    for key,v in arms.items():
        b = m+np.where(locked,0.,v)>=0
        pred[key] = b
        score = metrics(y,b)
        summary[key] = {k:score[k] for k in NAMES}
        for k,sl in (('act',slice(4)),('exp',slice(4,None))):
            changed = (b!=base)[:,sl]
            correct = (b==y)[:,sl]
            summary[key][k] = {a:int((changed&(correct==c)&(b[:,sl]==p)).sum()) for a,c,p in (
                ('add_good',True,True),('add_bad',False,True),('remove_good',True,False),('remove_bad',False,False))}
        print(key,*[round(score[k],6) for k in NAMES],flush=True)
    with threadpool_limits(limits=1):
        ci = {k:paired(y,dict(live=pred[k],sham=pred[k+'_sham'],no_read=base,unscaled=pred['unscaled']),
                       t['sources'],2000,seed) for k in ('scaled','licensed')}
    counts = {k:np.bincount(v.sum(1),minlength=3).tolist() for k,v in [('margin',mask),('licensed',request)]}
    return dict(result=summary,intervals=ci,reads=counts)


def run(root,dest,tag,train,approve,hold,batch):
    if (dest.exists() or root.resolve() in dest.resolve().parents or min(train,approve,hold,batch)<1
            or any(n%30 for n in (train,approve,hold)) or 30%batch):
        raise ValueError('Fresh report and full effective batches required')
    m,sha,cfg,ds,splits,net,dep = snapshot(root,tag)
    tau = dep['tau'].cpu().numpy()
    seed = m['seed']
    roles = reader_splits(ds,splits,m['config']['repair'])
    rng = random.Random(seed+481)
    learn,check,approve_ids = [rng.sample(roles[k],n) for k,n in
                               [('proposal',train),('route',hold),('approval',approve)]]
    groups = [{prefix(ds.samples[i].file_name) for i in ids} for ids in (learn,approve_ids,check,roles['C'])]
    if len(set.union(*groups))!=sum(map(len,groups)):
        raise AssertionError('Cross-role source collision')
    def feed(ids,eval_mode=True):
        return stream(net,dep,ds,ids,cfg,seed,batch,eval_mode)
    w,trace = train_head(feed(learn,False),m['config']['head_lr'])
    approval = observe(w,feed(approve_ids),tau)
    scale,prices,rule = license_rule(approval)
    print('SLOPES',rule['task'],'CELLS',int((prices>0).sum()),flush=True)
    trial = observe(w,feed(check),tau)
    summary = evaluate(trial,scale,prices,seed)
    deps = [Path(__file__),*(Path(__file__).with_name('ci26_'+k+'.py') for k in
            ('locus_trial','cut_guard','pair_license','transport','sidefit','joint_check'))]
    atomic(dest,dict(identity=m['identity'],base=sha,tag=tag,calibration=dep['hash'],trace=trace,
                     inputs={p.name:file_sha256(p) for p in deps},batch=batch,rule=rule,summary=summary,
                     train=[ds.samples[i].file_name for i in learn],approve=approval['names'],hold=trial['names'],
                     scope='Training RGB only. Primary saw all three roles. Frozen focal questions and cut. '
                           'Slope fit on approval, cross-fitted slopes price the pre-read table. '
                           'Held-out dense replay with at most one request per task; no sequential feedback, '
                           'no latency inference. Exploratory paired intervals.'))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('tag')
    for k,n in (('train',3000),('approve',3000),('hold',1500),('batch',6)):
        p.add_argument('--'+k,type=int,default=n)
    run(**vars(p.parse_args()))
