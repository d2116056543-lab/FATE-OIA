"""One locked RGB test of dual-view conditional writes and an out-of-fold veto."""
import argparse
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from ci26_selection_gate import assign
from ci26_transport import snapshot
from ci26_twin_trial import collect
from fate_oia.engine.ci26_base import (atomic, digest_state, file_sha256, loader, prefix, replay,
                                      remap_horizontal_flip_actions, task_state, truth)
from fate_oia.engine.ci26_deploy import deploy, metrics, NAMES
from fate_oia.engine.ci26_eval import save_table
from fate_oia.engine.ci26_learn import reader_splits


@torch.no_grad()
def capture(model, dep, cfg, ds, ids, seed, batch, split, policy=None):
    start = time.monotonic()
    names, rows = [], []
    for cpu in loader(ds,ids,cfg,batch,0,seed):
        image = cpu['image'].cuda()
        names.extend(cpu['file_name'])
        with torch.autocast('cuda',dtype=torch.bfloat16):
            mirror, flipped = collect(model(image.flip(-1),action_scale=1.,reason_scale=.6))
            model.action_evidence.ci26_trace = policy is not None
            try:
                out = model(image,action_scale=1.,reason_scale=.6)
            finally:
                model.action_evidence.ci26_trace = False
            original, raw = collect(out)
        p = deploy(raw,remap_horizontal_flip_actions(flipped[:,:4]),dep)
        z = torch.cat((torch.logit(p[:,:4].clamp(1.e-12,1-1.e-12)), raw[:,4:].double()),1)
        m = z-torch.logit(dep['tau'])
        if not torch.equal(m>=0,p>=dep['tau']):
            raise ValueError('Changed deployed boundary')
        row = dict(m=m,z=z,p=p,original=original,flipped=mirror)
        if policy is not None:
            from ci26_reopen import replay as intervene, predicate_contrast
            from fate_oia.models.ci26_scene import scene
            s = scene(out,p,dep['tau'],raw,remap_horizontal_flip_actions(flipped[:,:4]))
            row['hint'] = predicate_contrast(s,policy.reader)
            if split=='test':
                extra = intervene(policy,s,dep['ref'])
                row.update({'stop_'+k:v for k,v in extra.items()})
            del s
        del out
        if split=='fit':
            row['label'] = truth(cpu).bool()
        rows.append({k:v.cpu().numpy() for k,v in row.items()})
        if len(names)%300==0 or len(names)==len(ids):
            print('TWIN-CHECK',split,len(names),round(time.monotonic()-start,1),
                  torch.cuda.max_memory_reserved()//2**20,flush=True)
    x = {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    if (len(set(names))!=len(ids) or names!=[ds.samples[i].file_name for i in ids] or
            not all(np.isfinite(v).all() for v in x.values())):
        raise ValueError('Missing or non-finite row')
    return x,names


def training_ids(ds, test, roles, seed, n=3600):
    excluded = {prefix(r.file_name) for r in test.samples}
    rng = random.Random(seed+4180)
    ids = []
    for role in ('proposal','approval','route'):
        pool = [i for i in roles[role] if prefix(ds.samples[i].file_name) not in excluded]
        ids.extend(rng.sample(pool,n//3))
    if len(ids)!=n or len(set(ids))!=n:
        raise ValueError('Expected three disjoint pools')
    return ids


def run(origin,reference,dest,smoke=False,pilot=None):
    if (dest.suffix!='.json' or dest.exists() or dest.with_suffix('.npz').exists() or
            dest.resolve().parent!=origin.resolve().parent or dest.resolve().parent!=reference.resolve().parent):
        raise ValueError('Use fresh external output')
    torch.cuda.set_per_process_memory_fraction(.28)
    aux = dest.with_name(dest.stem+'_challenge.json')
    if pilot is not None and (aux.exists() or aux.with_suffix('.npz').exists()):
        raise ValueError('Existing controls must not be overwritten')
    tag = 'base_avg04_08'
    orig = reference/'test'/(tag+'.npz')
    if file_sha256(orig)!='845eb23475d04ce3dff17be869723064bdea7d583fba790db4c913283415767d':
        raise ValueError('Unexpected pre-read reference')
    meta,sha,cfg,ds,splits,net,dep = snapshot(origin,tag)
    if sha!='06bda0e27b6a2d2e63d476ef766f8534c55202806353ac49056b429dbe639cbe':
        raise ValueError('Unexpected source weights')
    initial = digest_state(task_state(net))
    test = replay.make_dataset(cfg,'test')
    if len(test)!=4572 or test.missing_image or test.missing_reason:
        raise ValueError('Incomplete test population')
    seed = meta['seed']
    roles = reader_splits(ds,splits,meta['config']['repair'])
    n, size = (450,60) if smoke else (3600,4572)
    ids = training_ids(ds,test,roles,seed,n)
    policy = None
    if pilot is not None:
        from ci26_reopen import load_policy
        from ci26_crossview import challenge
        policy,policy_meta = load_policy(pilot,meta,net,cfg,sha,dep)
    train, fit_names = capture(net,dep,cfg,ds,ids,seed,15,'fit',policy)
    probe, names = capture(net,dep,cfg,test,list(range(size)),seed,15,'test',policy)
    if digest_state(task_state(net))!=initial:
        raise RuntimeError('Primary mutated')
    labels = train.pop('label')
    p0 = probe.pop('p')
    train.pop('p')
    x = {k:np.concatenate([train[k],probe[k]]) for k in train}
    sources = np.asarray([prefix(k) for k in fit_names+names])
    if set(sources[:n]) & set(sources[n:]):
        raise ValueError('Proposer saw a test source')
    with threadpool_limits(limits=1):
        gate,edits,diag = assign(x,labels,sources,n)
        if pilot is not None:
            novel,info,counts = challenge(x,labels,sources,n)
            stop = {k[5:]:v for k,v in probe.items() if k.startswith('stop_')}
            if digest_state(policy.state_dict())!=policy_meta['policy']:
                raise ValueError('Reader was mutated')
            with np.load(pilot/'test/paired_all.npz',allow_pickle=False) as data:
                np.testing.assert_array_equal(names,data['names'][:size])
                np.testing.assert_array_equal(stop['edit_policy'],data['b'][:size]^(probe['m']>=0))
                np.testing.assert_array_equal(stop['cost_policy'],data['spent'][:size])
    # Test labels become available only after the entire set of decisions is fixed.
    with np.load(orig,allow_pickle=False) as data:
        np.testing.assert_array_equal(names,data['names'][:size])
        np.testing.assert_array_equal(p0,data['p'][:size])
        np.testing.assert_array_equal(dep['tau'].cpu().numpy(),data['tau'])
        y,old = data['y'][:size],data['b'][:size]
    np.testing.assert_array_equal(probe['m']>=0,old)
    edits['zero'] = np.zeros_like(old)
    scores = {}
    for key, change in edits.items():
        scores[key] = metrics(y,old^change)
        if key in ('zero','live','pre','alien','wrong','post_live','decisive_live','prior_veto_live'):
            print(key,*(round(scores[key][k],6) for k in NAMES),flush=True)
    # Only decisions, posteriors and diagnostics leave memory; no RGB / visual features.
    save_table(dest.with_suffix('.npz'),dict(names=names,**diag,**{'edit_'+k:v for k,v in edits.items()}))
    files = [Path(__file__), *(Path(__file__).with_name('ci26_'+s+'.py') for s in
             ('selection_gate','twin','twin_trial','path_audit','net_gate','factor_bank','transport'))]
    atomic(dest,dict(identity=meta['identity'],base=sha,initial=file_sha256(orig),tag=tag,smoke=smoke,
           calibration=dep['hash'],inputs={p.name:file_sha256(p) for p in files},scores=scores,
           fit_names=fit_names,model={k:np.asarray(v).tolist() for k,v in gate.items()},
           decisions=file_sha256(dest.with_suffix('.npz')),test_rows=size,
           scope='Frozen primary trained on all official training RGB. Additional heads exclude test prefixes. '
                 'No test cut fit. Image-specific post-read veto, not a second spatial read or fresh training.'))
    if pilot is not None:
        stop_edits = {k[5:]:v for k,v in stop.items() if k.startswith('edit_')}
        if set(novel)&set(stop_edits):
            raise ValueError('Duplicate control name')
        all_edits = dict(novel,**stop_edits)
        scores = {k:metrics(y,old^change) for k,change in all_edits.items()}
        for k in ('policy','open','force','force_no_history','late_only','innov','cal_innov','no_action'):
            print(k,*(round(scores[k][metric],6) for metric in NAMES),flush=True)
        save_table(aux.with_suffix('.npz'),dict(names=names,**stop,**info,**{'edit_'+k:v for k,v in novel.items()}))
        files.extend(Path(__file__).with_name('ci26_'+s+'.py') for s in ('reopen','crossview'))
        atomic(aux,dict(identity=meta['identity'],base=sha,reference=file_sha256(orig),parent=file_sha256(dest),
               pilot=policy_meta,scores=scores,smoke=smoke,gate=counts,n=size,fit_n=n,
               code={p.name:file_sha256(p) for p in files},decisions=file_sha256(aux.with_suffix('.npz')),
               peak_mib=torch.cuda.max_memory_reserved()//2**20,
               scope='Fixed pilot stop interventions and separate source-held-out cross-view calibration. '
                     'No backbone updates. Not a new complete training or a blind test.'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for arg in ('origin','reference','dest'):
        parser.add_argument(arg,type=Path)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--pilot',type=Path)
    run(**vars(parser.parse_args()))
