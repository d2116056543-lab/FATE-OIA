"""RGB-only factor strength x pre-read policy x post-read conditional value experiment."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from ci26_factor_bank import Factors, TARGET, OWNER
from ci26_factor_strength import allocation
from ci26_factor_trial import collect, report
from ci26_net_gate import evaluate_gate, fields
from ci26_transport import snapshot
from fate_oia.engine.ci26_base import atomic, digest_state, file_sha256, prefix, task_state
from fate_oia.engine.ci26_deploy import metrics, NAMES
from fate_oia.engine.ci26_eval import paired


def score(changes,y,old,groups,seed):
    predictions = dict(zero=old,**{name:old^flips for name,flips in changes.items()})
    result = {}
    for name,b in predictions.items():
        if any(((b!=old)[:,sl].sum(1)>1).any() for sl in (slice(4),slice(4,None))):
            raise RuntimeError('Multiple changes to a task in one read')
        values = metrics(y,b)
        for key,sl in [('act',slice(4)),('exp',slice(4,None))]:
            add = b[:,sl]&~old[:,sl]
            drop = ~b[:,sl]&old[:,sl]
            t = y[:,sl]
            counts = np.stack([add&t,add&~t,drop&~t,drop&t]).sum(1)
            values[key] = counts.sum(1).tolist()
            values[key+'_by_class'] = counts.T.tolist()
        result[name] = values
        if name in ('zero','original_raw','centered_raw','net_raw','net_live','net_sham','net_donor','net_pre'):
            print(name,*[round(values[k],6) for k in NAMES],values['act'],values['exp'],flush=True)
    controls = {k:predictions['net_'+k] for k in ('live','sham','donor','swap','pool','pre')}
    controls.update(zero=old,centered=predictions['centered_live'],original=predictions['original_live'])
    return result,paired(y,controls,groups,2000,seed)


def run(root,folder,dest):
    if dest.exists() or root.resolve() in dest.resolve().parents:
        raise ValueError('Choose a fresh non-primary report')
    info = json.loads((folder/'manifest.json').read_bytes())
    meta,sha,cfg,ds,splits,net,dep = snapshot(root,info['tag'])
    primary = digest_state(task_state(net))
    if (sha,meta['identity'],dep['hash'])!=(info['base'],info['identity'],info['calibration']):
        raise ValueError('Frozen identity mismatch')
    names = info['names']
    ids,actual = allocation(ds,splits,meta,*(len(names[k]) for k in ('proposal','route','approval')))
    if names!=actual:
        raise ValueError('Reader roles changed')
    paths = [Path(__file__),Path(__file__).with_name('ci26_net_gate.py'),Path(__file__).with_name('ci26_map_bridge.py')]
    inputs = {path.name:file_sha256(path) for path in paths}
    for file,digest in info['inputs'].items():
        if file_sha256(Path(__file__).with_name(file))!=digest:
            raise ValueError('Input script changed: '+file)
    banks = torch.nn.ModuleDict()
    weights = {}
    for ep in (1,2,3):
        path = folder/('reader_%02d.pth'%ep)
        meta_epoch = json.loads(path.with_suffix('.json').read_bytes())
        ck = torch.load(path,map_location='cpu',weights_only=True)
        if (ck['base'],ck['epoch'],ck['digest'],file_sha256(path))!=(sha,ep,digest_state(ck['model']),meta_epoch['sha']):
            raise RuntimeError('Reader checkpoint mismatch')
        k = 'ep%d'%ep
        banks[k] = Factors()
        banks[k].load_state_dict(ck['model'],strict=True)
        weights[k] = meta_epoch
    fit_n = len(ids['approval'])
    batch,seed = info['batch'],info['seed']
    if fit_n%batch or len(ids['route'])%batch:
        raise ValueError('Do not mix fitting and evaluation donors')
    data,order = collect(banks.eval().cuda(),net,dep,ds,cfg,ids['approval']+ids['route'],batch,seed)
    if order!=names['approval']+names['route'] or primary!=digest_state(task_state(net)):
        raise RuntimeError('Primary or split drift')
    sources = np.array([prefix(n) for n in order])
    fit,rows = np.arange(fit_n),np.arange(fit_n,len(order))
    y = data['y'].astype(bool)
    old = data['m'][rows]>=0
    results = {}
    with threadpool_limits(limits=1):
        for k in banks:
            x = fields(data,k,np.asarray(TARGET),np.asarray(OWNER))
            change,info_gate = evaluate_gate(x,fit,rows,y[fit],sources)
            results[k] = dict(routes=info_gate)
            stats,ci = score(change,y[rows],old,sources[rows],seed)
            raw = report({name:v[rows] for name,v in data.items()},k,order[fit_n:],seed)
            if (info_gate['original']['count']!=raw['selection'] or
                    any(stats['original_raw'][j]!=raw['scores']['live'][j] for j in (*NAMES,'TP','FP','FN'))):
                raise RuntimeError('Raw routing failed reproduction')
            results[k].update(scores=stats,intervals=ci,original=raw)
            print('ROUTES',k,info_gate,flush=True)
    atomic(dest,dict(manifest=info,inputs=inputs,weights=weights,results=results,
        scope='Single-read frozen training diagnostics. Primary saw all training images. '
              'No cached features. Approval labels only to train the gate and cross-fit net value. '
              'Candidate keys fixed across counterfactual reads, approvals recomputed. Pre is an '
              'additional calibration-only control. Original and centered force one read each. '
              'Net can stop. Confidence intervals resample sources conditional on donor assignment; '
              'not corrected for repeated trials. Counts: add good, add bad, drop good, drop bad.'))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('root','folder','dest'):
        p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
