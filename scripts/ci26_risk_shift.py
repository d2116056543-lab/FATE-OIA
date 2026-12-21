"""Audit a fixed checkpoint's correction opportunities; never train on test predictions."""
import argparse
import hashlib
import json
from pathlib import Path
import random

import numpy as np


def cells(y,p,tau):
    if (p.shape!=y.shape or p.ndim!=2 or p.shape[1]!=25 or len(tau)!=25
            or not np.isfinite(p).all() or not np.isin(y,[0,1]).all() or
            (p<0).any() or (p>1).any() or not ((tau>0)&(tau<1)).all()):
        raise ValueError('Expected valid aligned deployment probabilities and labels')
    b = p>=tau
    q = np.clip(p.astype(float),1.e-12,1-1.e-12)
    width = np.abs(np.log(q/(1-q))-np.log(tau/(1-tau)))
    bucket = np.searchsorted([.125,.25,.5,.75,1.,1.5],width,side='left')
    idx = np.arange(25)*14+7*b+bucket
    total = np.bincount(idx.ravel(),minlength=350)
    errors = np.bincount(idx[b!=y],minlength=350)
    count = np.stack((total,errors),-1).reshape(25,2,7,2)
    if not (count[...,0].sum()==p.size and count[...,1].sum()==np.count_nonzero(b!=y)):
        raise AssertionError('Lost label slots')
    return count,idx,b!=y


def rates(table):
    n,err = table.reshape(-1,2).sum(0)
    return dict(slots=int(n),errors=int(err),rate=float(err/n) if n else None)


def profile(table):
    result = {}
    for name,sl in [('act',slice(4)),('exp',slice(4,None))]:
        x = table[sl]
        result[name] = dict(all=rates(x),near=rates(x[:,:,:3]),reachable=rates(x[:,:,:6]),
                            below=rates(x[:,0,:6]),above=rates(x[:,1,:6]),far=rates(x[:,:,6:]))
    return result


def standardize(train,test,minimum=20):
    # Test-frequency standardization is descriptive only; report unsupported cells too.
    out = {}
    for name,sl in [('act',slice(4)),('exp',slice(4,None))]:
        a,b = train[sl,:,:6],test[sl,:,:6]
        valid = (a[...,0]>=minimum)&(b[...,0]>=minimum)
        n = int(b[...,0][valid].sum())
        raw = rates(b)
        if n==0:
            out[name] = dict(n=0,covered=0.)
            continue
        weights = b[...,0][valid]/n
        train_risk = a[...,1][valid]/a[...,0][valid]
        test_risk = b[...,1][valid]/b[...,0][valid]
        out[name] = dict(n=n,covered=n/raw['slots'],cells=int(valid.sum()),
                         train=float(weights@train_risk),test=float(weights@test_risk),
                         difference=float(weights@(test_risk-train_risk)),
                         mean_abs_difference=float(weights@np.abs(test_risk-train_risk)))
    return out


def collect(root,tag,dest,count,batch):
    import torch
    from ci26_transport import snapshot
    from fate_oia.engine.ci26_base import file_sha256,loader,truth,prefix,atomic
    from fate_oia.engine.ci26_deploy import views,metrics,NAMES
    from fate_oia.engine.ci26_learn import reader_splits
    if dest.exists() or root.resolve() in dest.resolve().parents or min(batch,count)<1:
        raise ValueError('Need new external diagnostic file')
    m,sha,cfg,ds,splits,net,dep = snapshot(root,tag)
    groups = reader_splits(ds,splits,m['config']['repair'])
    rng = random.Random(m['seed']+4180)
    roles = ('proposal','approval','route')
    indices = [rng.sample(groups[k],count) for k in roles]
    ids = sum(indices,[])
    names,p,y = [],[],[]
    for cpu in loader(ds,ids,cfg,batch,0,m['seed']):
        p.append(views(net,dict(image=cpu['image'].cuda()),dep,False)[0].cpu().numpy())
        y.append(truth(cpu).bool().numpy())
        names.extend(cpu['file_name'])
        if not len(names)%300 or len(names)==len(ids):
            print('RISK',len(names),len(ids),torch.cuda.max_memory_reserved()//2**20,flush=True)
    if names!=[ds.samples[i].file_name for i in ids] or len(set(names))!=len(ids):
        raise ValueError('Training rows changed')
    p,y = np.concatenate(p),np.concatenate(y)
    tau = dep['tau'].cpu().numpy()
    table,_,_ = cells(y,p,tau)
    parts = {k:cells(a,b,tau)[0] for k,a,b in zip(roles,np.split(y,3),np.split(p,3))}
    if not np.array_equal(sum(parts.values()),table):
        raise AssertionError('Role count mismatch')
    f = metrics(y,p>=tau)
    print(profile(table),flush=True)
    atomic(dest,dict(identity=m['identity'],base=sha,tag=tag,calibration=dep['hash'],tau=tau.tolist(),
                     script=file_sha256(Path(__file__)),n=len(names),sources=len(set(map(prefix,names))),
                     order=hashlib.sha256(json.dumps(names).encode()).hexdigest(),counts=table.tolist(),
                     by_role={k:v.tolist() for k,v in parts.items()},f1={k:f[k] for k in NAMES},
                     scope='Train RGB only. Equal row counts per reader role. Primary saw all rows.'))


def analyze(report,base,dest):
    from ci26_epoch_pairs import verify
    r = json.loads(report.read_bytes())
    meta = json.loads(base.with_suffix('.json').read_bytes())
    with np.load(base.with_suffix('.npz'),allow_pickle=False) as pack:
        data = dict(pack)
    verified = verify(meta,data)
    if (verified['endpoint']!='initial' or r['tag']!=meta['tag'] or meta['calibration']!=r['calibration']
            or not np.array_equal(data['tau'],r['tau']) or data['spent'].any()):
        raise ValueError('Prediction endpoint mismatch')
    train = np.asarray(r['counts'])
    test,_,_ = cells(data['y'],data['p'],data['tau'])
    if not np.array_equal(train[...,0].sum((1,2)),np.full(25,r['n'])):
        raise ValueError('Incomplete training counts')
    output = dict(tag=r['tag'],calibration=r['calibration'],base=r['base'],train=profile(train),test=profile(test),
                  standardized=standardize(train,test),by_role={k:profile(np.asarray(v)) for k,v in r['by_role'].items()},
                  counts_test=test.tolist(),scope='Same epoch and deployment cuts. No test fitting. Widths '
                  'are absolute logit margins: near <= .5, reachable <= 1.5 (amplitude upper bound, not '
                  'actual proposal coverage). Standardize only same label, prediction side and fixed margin '
                  'stratum, at least 20 label slots per split. No independent primary holdout claimed.')
    with dest.open('x',encoding='utf8') as f:
        json.dump(output,f,allow_nan=False,indent=2)
    print(output['standardized'])


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest='action',required=True)
    run = commands.add_parser('collect')
    run.add_argument('root',type=Path)
    run.add_argument('tag')
    run.add_argument('dest',type=Path)
    run.add_argument('--count',type=int,default=1200)
    run.add_argument('--batch',type=int,default=6)
    check = commands.add_parser('compare')
    for key in ('report','base','dest'):
        check.add_argument(key,type=Path)
    args = vars(parser.parse_args())
    (collect if args.pop('action')=='collect' else analyze)(**args)
