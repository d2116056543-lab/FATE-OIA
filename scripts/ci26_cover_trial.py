"""Matched 30-vector retrieval trial with source-disjoint fit, scaling and evaluation."""
import argparse
from pathlib import Path
import random

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from ci26_diverse_sites import locations,measure,move_sites
from ci26_joint_check import guided
from ci26_locus_trial import two_reads
from ci26_map_bridge import source_intervals
from ci26_transport import snapshot
from fate_oia.engine.ci26_anchor import source_folds
from fate_oia.engine.ci26_base import atomic,digest_state,file_sha256,loader,prefix,task_state,truth
from fate_oia.engine.ci26_deploy import NAMES,metrics,views
from fate_oia.engine.ci26_eval import paired
from fate_oia.engine.ci26_learn import reader_splits
from fate_oia.engine.ci26_node_fit import learn,normalize
from fate_oia.engine.ci26_polar_probe import statistics,fit
from fate_oia.models.ci26_policy import start,margin


def stream(net,dep,ds,ids,cfg,seed,batch,stage):
    policy = net.foundation.trunk.acquisition
    names = []
    for cpu in loader(ds,ids,cfg,batch,0,seed):
        s = views(net,dict(image=cpu['image'].cuda()),dep,True)
        st = start(s)
        inst = guided(policy,s,st,0)
        m = margin(s,st)
        ctx = torch.cat((m.clamp(-5,5)[:,None].expand(-1,25,-1),m.tanh()[...,None]),-1)
        points = locations(policy,s,inst)
        if stage=='hold':
            points.update({k+'_sham':move_sites(v) for k,v in list(points.items())})
        features,similarity = {},{}
        for k,sites in points.items():
            if not (sites.flatten(2).sort(-1).values.diff(dim=-1)>0).all():
                raise AssertionError('Duplicate observation')
            features[k],similarity[k] = measure(s['raw'],sites)
        y = truth(cpu).cuda()
        files = cpu['file_name']
        names.extend(files)
        yield ctx,m,st['z'],st['p'],y,features,similarity,files
        del s,st,inst,features,similarity
        if len(names)%300==0 or len(names)==len(ids):
            print('COVER',stage,len(names),torch.cuda.max_memory_reserved()//2**20,flush=True)
    if names!=[ds.samples[i].file_name for i in ids]:
        raise AssertionError('Unexpected image order')


def train(data):
    # Accumulate only cross moments. Predict the truth residual after all 25 initial margins.
    store = {}
    for c,m,_,_,y,f,_,_ in data:
        for k,v in statistics(c,y,f,.2+torch.exp(-m.abs())).items():
            if k in store:
                store[k].add_(v)
            else:
                store[k] = v
    return fit(store)


def project(data,directions):
    values,names = [],[]
    for c,m,z,p,y,f,similarity,files in data:
        scores = {k:(v*directions[k.split('_')[0]]).sum(-1) for k,v in f.items()}
        row = dict(c=c,m=m,z=z,p=p,y=y,**scores,**{'sim_'+k:v for k,v in similarity.items()})
        values.append({k:v.double().cpu().numpy() for k,v in row.items()})
        names.extend(files)
    return {k:np.concatenate([r[k] for r in values]) for k in values[0]},names


def test(table,names,tau,weights,seed):
    m,z,y,p = [table[k] for k in ('m','z','y','p')]
    y = y.astype(bool)
    c = np.concatenate((np.ones_like(m[...,None]),table['c']),-1)
    base = p>=tau
    if not np.array_equal(m>=0,base):
        raise AssertionError('Original threshold drift')
    groups = np.array([prefix(n) for n in names])
    chosen = two_reads(torch.from_numpy(m)).numpy()
    if (chosen.sum(1)>2).any():
        raise AssertionError('Question budget exceeded')
    moves = {'no_read':np.zeros_like(m)}
    for name,w in weights.items():
        for key in (name,name+'_sham'):
            normalized = normalize(c,table[key],w['context'],w['rms'])
            d = np.clip(normalized*w['scale'],-1.5,1.5)
            d = np.where((p>0)&(p<1),d,0.)
            moves[key] = d*w['gate']
            moves[key+'_open'] = d
    bits,result,gains = {},{},{}
    for key,d in moves.items():
        b = np.where(chosen&(d!=0),z+d>=np.log(tau/(1-tau)),base)
        bits[key] = b
        gains[key] = np.logaddexp(0,z)-np.logaddexp(0,z+d)+y*d
        score = metrics(y,b)
        row = {k:score[k] for k in NAMES}
        row['counts'] = {k:score[k] for k in ('TP','FP','FN')}
        for k,sl in [('act',slice(4)),('exp',slice(4,None))]:
            changed = (b!=base)[:,sl]
            right = (b==y)[:,sl]
            near = np.abs(m[:,sl])<=1.5
            sim = table.get('sim_'+key.replace('_open',''))
            row[k] = dict(fix=int((changed&right).sum()),harm=int((changed&~right).sum()),
                          positive_fixes=int((changed&right&y[:,sl]).sum()),
                          near_gain=float(gains[key][:,sl][near].mean()) if near.any() else None,
                          similarity=float(sim[:,sl].mean()) if sim is not None else None)
        result[key] = row
        if not key.endswith('_open'):
            print(key,*[round(row[k],6) for k in NAMES],flush=True)
    intervals = paired(y,dict(live=bits['diverse'],**{k:bits[k] for k in
             ('no_read','local','static','top','diverse_sham')}),groups,2000,seed)
    diff = {}
    for k,sl in [('act',slice(4)),('exp',slice(4,None))]:
        delta = {name:(gains['diverse']-gains[name])[:,sl] for name in intervals}
        diff[k] = source_intervals(delta,chosen[:,sl],groups,seed)
    return dict(results=result,intervals=intervals,conditional_bce=diff,
                requests=np.bincount(chosen.sum(1),minlength=3).tolist())


@torch.no_grad()
def run(root,dest,tag,train_n,approve,hold,batch):
    if dest.exists() or root.resolve() in dest.resolve().parents or min(train_n,approve,hold,batch)<1:
        raise ValueError('Use new external output with nonempty sampling')
    meta,sha,cfg,ds,splits,net,dep = snapshot(root,tag)
    before = digest_state(task_state(net))
    seed = meta['seed']
    roles = reader_splits(ds,splits,meta['config']['repair'])
    rng = random.Random(seed+481)
    a,b,c = [rng.sample(roles[k],n) for k,n in [('proposal',train_n),('route',hold),('approval',approve)]]
    groups = [{prefix(ds.samples[i].file_name) for i in ids} for ids in (a,b,c,roles['C'])]
    if len(set.union(*groups))!=sum(map(len,groups)):
        raise ValueError('Role leakage')
    def feed(ids,stage):
        return stream(net,dep,ds,ids,cfg,seed,batch,stage)
    directions = train(feed(a,'train'))
    if not all(torch.isfinite(d).all() for d in directions.values()):
        raise ValueError('Invalid direction')
    scale,names = project(feed(c,'approval'),directions)
    weights,log = {},{}
    with threadpool_limits(limits=1):
        for k in directions:
            weights[k],log[k] = learn(scale['c'],scale[k],scale['m'],scale['y'],source_folds(names))
            print('AUTHORIZED',k,log[k]['enabled'].count(True),flush=True)
    table,held = project(feed(b,'hold'),directions)
    with threadpool_limits(limits=1):
        report = test(table,held,dep['tau'].cpu().numpy(),weights,seed)
    if digest_state(task_state(net))!=before:
        raise ValueError('Base drift')
    files = [Path(__file__),*(Path(__file__).with_name('ci26_'+k+'.py') for k in
             ('diverse_sites','transport','map_bridge','locus_trial','joint_check'))]
    atomic(dest,dict(tag=tag,base=sha,identity=meta['identity'],calibration=dep['hash'],batch=batch,
        train=[ds.samples[i].file_name for i in a],approve=names,hold=held,diagnostics=log,report=report,
        inputs={v.name:file_sha256(v) for v in files},scope='Training RGB only. Full primary saw every row. '
        'Same two questions at most per image; all arms gather two groups of five native points at '
        'three depths. Offline dense candidate comparison; no latency or learned-stop claims. '
        'Open arms bypass stability gate, not scaling. No threshold fitting on the held set.'))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('tag')
    for k,n in (('train_n',3000),('approve',3000),('hold',1500),('batch',6)):
        p.add_argument('--'+k,type=int,default=n)
    run(**vars(p.parse_args()))
