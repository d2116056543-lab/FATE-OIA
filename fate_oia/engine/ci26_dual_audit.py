"""Paired RGB replay of task-specific transforms without an extra purchase."""
import argparse
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from fate_oia.engine.ci26_base import atomic,file_sha256,object_sha256,replay
from fate_oia.engine.ci26_bench import setup
from fate_oia.engine.ci26_deploy import metrics,NAMES
from fate_oia.engine.ci26_eval import paired,save_table
from fate_oia.engine.ci26_infer import restore
from fate_oia.engine.ci26_node_replay import detail,stream
from fate_oia.engine.ci26_prefix import groups,summarize
from fate_oia.models.ci26_dual_read import dual


def run_batch(pol,s,ref):
    orig,_ = pol(s,ref)
    live,path = dual(pol,s,ref)
    result = dict(orig=s['p0'],deployed=orig['p'],deployed_cost=orig['spent'],live=live['p'],live_cost=live['spent'])
    for k in ('no_content','displaced','preplanned'):
        state,_ = dual(pol,s,ref,fixed=path,mode=k)
        result[k] = state['p']
        result[k+'_cost'] = state['spent']
    for k,options in [('swapped',dict(swap=True)),('no_rollback',dict(retain=True)),
                      ('prior_reason',dict(prior_reason=True))]:
        state,_ = dual(pol,s,ref,**options)
        result[k] = state['p']
        result[k+'_cost'] = state['spent']
    for i,r in enumerate(path):
        written = r['decision']['approved'][:,0]
        result['joint'+str(i)] = written[:,:4].any(1)&written[:,4:].any(1)
    return result


@torch.no_grad()
def run(root,dest):
    if dest.exists() or root.resolve() in dest.resolve().parents:
        raise ValueError('Preserve source and all previous analyses')
    cfg,train,test,_,_ = setup(replay.load_config('configs/vetra_ci26.yaml'))
    model,pol,dep = restore(root/'deployment.pth')
    if pol.reserve or not pol.reader.wide or not pol.navigation_ready.item():
        raise ValueError('Unexpected model')
    rows,names = [],[]
    for s,y,files in stream(test,list(range(len(test))),cfg,20260806,model,dep,'dual'):
        row = run_batch(pol,s,dep['ref'])
        rows.append({k:t.cpu().numpy() for k,t in dict(row,y=y.bool()).items()})
        names.extend(files)
    data = {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    tau = dep['tau'].cpu().numpy()
    with np.load(root/'test/audit_best.npz',allow_pickle=False) as z:
        for k,v in dict(y=data['y'],names=names,p=data['deployed'],spent=data['deployed_cost'],tau=tau,orig=data['orig']).items():
            if not np.array_equal(v,z[k]):
                raise AssertionError('9b reference drift: '+k)
    y = data['y']
    src,same = groups(names,[r.file_name for r in train.samples])
    costs,bits = {},{}
    for k,v in data.items():
        if k=='y' or k.startswith('joint'):
            continue
        if k.endswith('_cost'):
            if not np.isin(v,[0,1,2]).all():
                raise ValueError('Unexpected payment')
            costs[k[:-5]] = dict(hist=np.bincount(v,minlength=3).tolist(),total=int(v.sum()),
                                 matched=int((v==data['live_cost']).sum()))
        else:
            if v.shape!=y.shape or not np.isfinite(v).all() or not ((v>=0)&(v<=1)).all():
                raise ValueError('Invalid probabilities')
            bits[k] = v>=tau
    if not np.array_equal(data['orig'],data['no_content']):
        raise ValueError('Unauthorized change')
    with threadpool_limits(limits=1):
        ci = paired(y,bits,src,5000,24251)
    scores = {k:metrics(y,v) for k,v in bits.items()}
    changes = {k:detail(y,bits['deployed'],v) for k,v in bits.items()}
    sub = {k:summarize(y[m],bits['deployed'][m],bits['live'][m]) for k,m in [('same',same),('new',~same)]}
    record = dict(n=len(names),model=file_sha256(root/'deployment.pth'),order=object_sha256(names),
                  metrics=scores,reads=costs,paired=ci,changes=changes,subgroups=sub,
                  joint_approvals=[int(data[k].sum()) for k in ('joint0','joint1')],
                  scope='Frozen 9b, same input and threshold. Two transforms, one purchase, joint adjudication. '
                        'Preplanned is priced using the original second-read schedule. Internal test development.')
    save_table(dest/'bits.npz',dict(y=y,names=names,**bits))
    atomic(dest/'result.json',record)
    print('DUAL', {k:[round(row[v],6) for v in NAMES] for k,row in scores.items()},flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('dest',type=Path)
    run(**vars(parser.parse_args()))
