"""Task-specific residual rights, with paid path and source-paired controls."""
import argparse
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from fate_oia.engine.ci26_base import atomic, file_sha256, object_sha256, replay
from fate_oia.engine.ci26_bench import setup
from fate_oia.engine.ci26_defer import decide
from fate_oia.engine.ci26_deploy import metrics
from fate_oia.engine.ci26_eval import paired
from fate_oia.engine.ci26_infer import restore
from fate_oia.engine.ci26_node_replay import detail, stream, verify
from fate_oia.engine.ci26_prefix import groups, summarize
from fate_oia.engine.ci26_residual import disjoint_sites
from fate_oia.models.ci26_innovation import NodeInnovation
from fate_oia.models.ci26_policy import start


def reason_only(s,changed):
    return dict(s,**{k:torch.cat((s[k][:,:4],changed[k][:,4:]),1) for k in ('p0','original')})


def protected_write(p,node,a,b):
    if p.shape!=node.shape or p.ndim!=2 or p.shape[1]!=25:
        raise ValueError('Mismatched predictions')
    owned = (a['decision']['approved'] | b['decision']['approved'])[:,0]
    owned[:,:4] = True
    return torch.where(owned,p,node)


def locked(policy,s,ref,path,node,mode):
    st = start(s)
    steps = []
    for t,record in enumerate(path):
        inst = policy.rebind(s,st,t,record['ins'])
        on = record['obs']['active'][:,0]
        if (on & ~inst['legal'][:,0]).any():
            raise ValueError('Path became illegal')
        values = None
        if mode=='displaced':
            cells,sites = disjoint_sites(policy.reader,inst,t+1)
            values = policy.reader.purchase(s,cells,inst['op'],on[:,None],sites=sites)
        st,r = policy.perform(s,st,t,inst,on,ref,mode=mode,values=values)
        steps.append(r)
    if not torch.equal(st['spent'],path[-1]['after']['spent']):
        raise ValueError('Unmatched control cost')
    return protected_write(st['p'],node,*steps)


@torch.no_grad()
def experiment(policy,s,ref,head):
    changed = reason_only(s,head(s,policy))
    node = changed['p0']
    reader,(a,b0) = policy(s,ref)
    end,b = decide(policy,s,ref,a)
    _,(early_a,_) = policy(changed,ref)
    early,_ = decide(policy,changed,ref,early_a)
    p = protected_write(end['p'],node,a,b)
    reverse = protected_write(end['p'],head(s,policy,'reverse')['p0'],a,b)
    no = locked(policy,s,ref,(a,b),node,'no_content')
    if not torch.equal(no,node) or not torch.equal(p[:,:4],end['p'][:,:4]):
        raise AssertionError('Unauthorized action or effect without observation')
    return dict(orig=s['p0'],reader=reader['p'],reader_cost=reader['spent'],prior=node,
                delayed=end['p'],delayed_cost=end['spent'],early=early['p'],early_cost=early['spent'],
                protect=p,protect_cost=end['spent'],reverse=reverse,no_content=no,
                stop_early=protected_write(reader['p'],node,a,b0),
                displaced=locked(policy,s,ref,(a,b),node,'displaced'))


def analyze(table,names,train,cut):
    src,overlap = groups(names,train)
    y = table['y'].astype(bool)
    preds,reads,rows = {},{},{}
    for name,z in table.items():
        if name=='y':
            continue
        if name.endswith('_cost'):
            if not np.isin(z,[0,1,2]).all():
                raise ValueError('Illegal cost')
            reads[name[:-5]] = np.bincount(z,minlength=3).tolist()
            continue
        if z.shape!=y.shape or not np.isfinite(z).all() or (z<0).any() or (z>1).any():
            raise ValueError('Invalid '+name)
        preds[name] = z>=cut
        rows[name] = metrics(y,preds[name])
    controls = ('orig','delayed','prior','early','reverse','displaced','stop_early')
    shifts = {k:detail(y,preds[k],preds['protect']) for k in controls}
    ci = paired(y,dict(live=preds['protect'],**{k:preds[k] for k in controls}),src,5000,24251)
    sub = {k:summarize(y[m],preds['orig'][m],preds['protect'][m])
           for k,m in [('same',overlap),('new',~overlap)]}
    return dict(metrics=rows,reads=reads,changes=shifts,paired=ci,subgroups=sub)


@torch.no_grad()
def run(root,source,weights,dest):
    if dest.exists() or any(p.resolve() in dest.resolve().parents for p in (root,source,weights.parent)):
        raise ValueError('Use a fresh result outside every source run')
    state = torch.load(weights,map_location='cpu',weights_only=True)
    if state['model']!=file_sha256(root/'deployment.pth'):
        raise ValueError('The residual was fitted for a different reader')
    opt = replay.load_config('configs/vetra_ci26.yaml')
    cfg,ds,test,_,_ = setup(opt)
    model,policy,dep = restore(root/'deployment.pth')
    head = NodeInnovation(state['weights']).cuda().eval()
    rows,names = [],[]
    for s,y,files in stream(test,list(range(len(test))),cfg,opt['seeds'][0],model,dep,'rights'):
        out = experiment(policy,s,dep['ref'],head)
        rows.append({k:v.cpu().numpy() for k,v in dict(out,y=y.bool()).items()})
        names.extend(files)
    table = {k:np.concatenate([row[k] for row in rows]) for k in rows[0]}
    cut = dep['tau'].cpu().numpy()
    check = verify(root,source,names,table,cut)
    with threadpool_limits(limits=1):
        result = analyze(table,names,[row.file_name for row in ds.samples],cut)
    result.update(model=state['model'],head=file_sha256(weights),order=object_sha256(names),
                  n=len(names),replayed=check,scope='Frozen pilot. Test-selected internal development. '
                  'Protection covers any paid write, even a later rollback. No visual feature cache.')
    atomic(dest,result)
    print('RIGHTS', {k:(v['Act_mF1'],v['Exp_mF1']) for k,v in result['metrics'].items()},flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for field in ('root','source','weights','dest'):
        parser.add_argument(field,type=Path)
    run(**vars(parser.parse_args()))
