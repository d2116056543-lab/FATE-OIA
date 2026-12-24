"""CI27 source-isolated feasibility screen. The official test is never scored here."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from fate_oia.engine.ci26_base import (OrderedImages, atomic, capture_rng_state, digest_state, file_sha256,
    load, log, make_base, move, object_sha256, prefix, replay, restore_rng_state, restore_task, seed_all, task_state, truth)
from fate_oia.engine.ci26_deploy import calibrate, device_copy, folds, thresholds, views
from fate_oia.engine.ci27_data import data, load_plan, split_indices
from fate_oia.engine.ci27_objective import train_loss
from fate_oia.engine.ci27_replay import atomic_npz, evaluate, raw_inputs
from fate_oia.engine.train_ci26 import check_batch_names, shuffled, source_id, verify_space
from fate_oia.models.ci27_evidence import Evidence


def checked_heads(folder, scan, g, ids, full):
    manifest = json.loads((folder/'manifest.json').read_bytes())
    ready = json.loads((folder/'FOLDS_READY.json').read_bytes())
    if (ready['identity'] != manifest['identity'] or manifest['data_sha256'] != file_sha256(scan)
            or manifest['full'] != full or manifest['task_init']!='random' or manifest['feature_cache']):
        raise RuntimeError('Invalid provenance or screen/full confusion')
    heads = []
    for f in range(4 if full else 5):
        path = folder/('primary_%d.pth'%f)
        if file_sha256(path) != ready['files'][str(f)]:
            raise ValueError('Changed fold checkpoint')
        ck = load(path)
        if ck['identity'] != ready['identity'] or ck['fold']!=f:
            raise ValueError('Wrong fold identity')
        if (ck['fit'],ck['calibration'],ck['held']) != split_indices(g,ids,f):
            raise ValueError('Cross-fitting leakage')
        # Legacy Replay packages a historically anchored decoder. It is not fold-isolated.
        del ck['dep']
        heads.append(ck)
    if sorted(i for h in heads[:4] for i in h['held']) != np.flatnonzero(ids>=0).tolist():
        raise ValueError('OOF training coverage')
    return heads, manifest


def reason_prior(z, y, names):
    groups = np.array([prefix(n) for n in names])
    p = z[:,4:].float().sigmoid().cpu().numpy()
    target = y[:,4:].cpu().numpy()
    cuts = np.stack([thresholds(p[fit],target[fit]) for fit,_ in folds(groups)])
    support = target.sum(0)
    weight = support / (support+10.)
    return (.5 + weight * (np.median(cuts,axis=0)-.5)).tolist()


@torch.no_grad()
def strict_calibration(model, ld, expected, cfg, opt):
    collected, names = [], []
    for batch in ld:
        check_batch_names([batch],expected,len(names))
        z,flip = views(model,move(batch))
        collected.append((z.cpu(),flip.cpu(),truth(batch)))
        names.extend(batch['file_name'])
    if names!=expected or len(set(names))!=len(names):
        raise ValueError('Bad calibration membership')
    z,flip,y = (torch.cat(parts,0) for parts in zip(*collected))
    # No training-wide threshold vector may cross the fold boundary. Action C and
    # decoder, normalization, reason cutpoints, and price references are fit anew.
    local_cfg = {'stage_c':dict(candidate_regularization_cs=cfg['stage_c']['candidate_regularization_cs'],
                                reason_threshold_prior=reason_prior(z,y,names))}
    dep = calibrate(z,flip,y,names,local_cfg,opt)
    return dep


def rebuild_heads(root, identity, heads, ds, images, model, cfg, opt):
    for f, head in enumerate(heads):
        cache = root/('calibration_%d.pth'%f)
        names = [ds.samples[i].file_name for i in head['calibration']]
        key = object_sha256([identity,f,names,digest_state(head['task'])])
        if cache.exists():
            saved = load(cache)
            if (saved['key']!=key or saved['dep']['hash']!=digest_state({k:v for k,v in saved['dep'].items() if k!='hash'})):
                raise ValueError('Stale calibration')
            head['dep'] = saved['dep']
            continue
        restore_task(model,head['task'])
        log(root,'strict_calibration_start',fold=f,n=len(names),identity=key)
        dep = strict_calibration(model,images.order(head['calibration']),names,cfg,opt)
        head['dep'] = dep
        atomic(cache,dict(key=key,dep=dep))
        log(root,'strict_calibration_complete',fold=f,n=len(names),decoder=dep['hash'],
            threshold=dep['tau'],source='fit_only',historical_prior=False)


def fold_order(heads, seed, batch):
    # Interleave short source-fold blocks; changing heads does not reread or cache the image.
    chunks = []
    for i,head in enumerate(heads[:4]):
        items = shuffled(head['held'],seed+17*i)
        n = 16*batch
        chunks.extend((i,items[j:j+n]) for j in range(0,len(items),n))
    random.Random(seed+911).shuffle(chunks)
    return chunks


def one_update(reader, optimizer, builder, primary, dep, batch, epoch, update, check=False):
    reader.train()
    inputs = raw_inputs(primary,batch['image'].cuda(non_blocking=True),dep)
    state = reader.propose(*inputs)
    optimizer.zero_grad(set_to_none=True)
    structured = builder.build(batch['file_name'],device=torch.device('cuda'))
    y = truth(batch).cuda(non_blocking=True)
    loss, stats, rollout = train_loss(reader,state,y,dep['ref'],structured,epoch,update)
    loss.backward()
    if any(p.grad is not None for p in primary.parameters()):
        raise AssertionError('Primary received a policy gradient')
    if check:
        blocks = ('summary','meta','semantic','contrast','first','after','pre','interaction','action','reason')
        for key in blocks:
            norm = sum(p.grad.float().norm() for p in getattr(reader,key).parameters() if p.grad is not None)
            if not norm > 0:
                raise RuntimeError('No gradient: '+key)
            stats['grad_'+key] = norm
    stats['norm'] = torch.nn.utils.clip_grad_norm_(reader.parameters(),1.,error_if_nonfinite=True)
    stats['loss'] = loss.detach()
    optimizer.step()
    return {k:float(v) for k,v in stats.items()},torch.stack(rollout,1).detach().cpu().numpy()


def smoke(root, cfg, opt, ds, split, model, reader, builder, optimizer, spec):
    # Exercise every operation on RGB before spending the outer holdout, with no fitted task weights.
    ids = np.flatnonzero(split==0)[:12].tolist()
    names = [ds.samples[i].file_name for i in ids]
    loader = OrderedImages(ds,cfg,6,0,spec['seed'])
    before = digest_state(task_state(model))
    cal = np.flatnonzero(split==1)[:120].tolist()
    calibration_names = [ds.samples[i].file_name for i in cal]
    if set(map(prefix,names)) & set(map(prefix,calibration_names)):
        raise RuntimeError('Smoke overlap')
    cfg['stage_c'].pop('reason_threshold_prior',None)
    dep = device_copy(strict_calibration(model,loader.order(cal),calibration_names,cfg,opt))
    log(root,'smoke_calibration',n=len(cal),hash=dep['hash'],historical_prior=False,tau=dep['tau'])
    for i,batch in enumerate(loader.order(ids)):
        stats,_ = one_update(reader,optimizer,builder,model,dep,batch,1+i*3,i*2,True)
        log(root,'smoke_gradient',epoch=1+i*3,**stats)
    if digest_state(task_state(model)) != before:
        raise RuntimeError('Smoke mutated primary')
    result = evaluate(root,'functional_only',model,reader,dep,loader.order(ids),names)
    atomic(root/'SMOKE.json',dict(source=spec['source'], samples=len(ids), endpoint='functional_only',
                                  raw_sha=result['hash'], primary_fixed=True, identity=object_sha256(spec),
                                  historical_prior=False,calibration_n=len(cal)))


def run(args):
    cfg,opt,ds,_ = data()
    cfg['stage_c'].pop('reason_threshold_prior',None)
    root = args.root.resolve()
    g,ids = load_plan(args.scan,ds,args.full)
    spec = dict(source=source_id(),data=file_sha256(args.scan),batch=args.batch, seed=args.seed, epochs=args.epochs,
                smoke=args.smoke,full=args.full, cache=False, official_test_scored=False, reader_lr=.0004,
                calibration='refit_every_fold_median_cut_shrink10',historical_thresholds=False,
                read_fee=.0025, task_init='random', outer=int((ids<0).sum()), screen_n=int((ids>=0).sum()))
    if not args.smoke:
        heads, prior = checked_heads(args.folds,args.scan,g,ids,args.full)
        if args.seed != prior['seed']:
            raise ValueError('Different seed')
        spec.update(primary_identity=prior['identity'], primary_epochs=prior['epochs'])
        passed = json.loads((args.gate/'SMOKE.json').read_bytes())
        if (not passed['primary_fixed'] or passed['source']!=spec['source'] or
                file_sha256(args.gate/'functional_only.npz') != passed['raw_sha']):
            raise ValueError('Smoke does not bind to current source')
    identity = object_sha256(spec)
    manifest = root/'manifest.json'
    if manifest.exists() and (not args.resume or json.loads(manifest.read_bytes())['identity']!=identity):
        raise RuntimeError('Run exists or changed')
    if (root/'SCREEN.json').exists() or (root/'READER_READY.json').exists():
        raise RuntimeError('Already complete')
    atomic(manifest,dict(identity=identity,**spec))
    log(root,'reader_protocol',**spec)
    seed_all(args.seed)
    model = make_base(cfg,opt).eval().requires_grad_(False)
    reader = Evidence(model.foundation.predicate_head.names,cfg['primary']['reason_grammar']).cuda()
    builder = replay.AIEStructuredEvidenceBuilder(cfg['primary']['scene_predicates'],cfg['data']['bdd100k_root'])
    optimizer = torch.optim.AdamW(reader.parameters(),lr=spec['reader_lr'],weight_decay=.01)
    if args.smoke:
        smoke(root,cfg,opt,ds,ids,model,reader,builder,optimizer,spec)
        return
    images = OrderedImages(ds,cfg,args.batch,args.workers,args.seed)
    rebuild_heads(root,identity,heads,ds,images,model,cfg,opt)
    latest = root/'reader_latest.pth'
    start, pos, update, ledger = 1,0,0,[]
    if args.resume:
        saved = load(latest)
        if saved['identity']!=identity:
            raise ValueError('Stale progress')
        reader.load_state_dict(saved['reader'])
        optimizer.load_state_dict(saved['optimizer'])
        start,pos,update,ledger = (saved[k] for k in ('epoch','block','update','ledger'))
        restore_rng_state(saved['rng'])
    for epoch in range(start,args.epochs+1):
        reader.risk.requires_grad_(epoch==1)
        blocks = fold_order(heads,args.seed+epoch,args.batch)
        for j,(f,items) in enumerate(blocks):
            if j < pos:
                continue
            assert all(ids[i]==f for i in items)
            head = heads[f]
            restore_task(model,head['task'])
            dep = device_copy(head['dep'])
            names = [ds.samples[i].file_name for i in items]
            offset = 0
            for batch in images.order(items):
                n = check_batch_names([batch],names,offset)
                stats,prop = one_update(reader,optimizer,builder,model,dep,batch,epoch,update,update==0)
                ledger.append(np.column_stack((items[offset:offset+n],np.full(n,f),prop)))
                update += 1
                offset += n
                if update==1 or update%50==0:
                    log(root,'reader_update',epoch=epoch,update=update,fold=f,block=j,blocks=len(blocks),
                        seen=sum(len(x) for x in ledger),peak_mib=torch.cuda.max_memory_reserved()//2**20,**stats)
            if offset!=len(items):
                raise RuntimeError('Incomplete reader block')
            if j%4==0 or j==len(blocks)-1:
                verify_space(root,opt)
                atomic(latest,dict(identity=identity,epoch=epoch,block=j+1,update=update,ledger=ledger,
                                   reader=reader.state_dict(),optimizer=optimizer.state_dict(),rng=capture_rng_state()))
        records = np.concatenate(ledger)
        if sorted(records[:,0].astype(int)) != np.flatnonzero(ids>=0).tolist() or not (records[:,4:]>0).all():
            raise RuntimeError('Missing OOF examples or invalid propensities')
        sha = atomic_npz(root/('paths_%02d.npz'%epoch),paths=records)
        log(root,'reader_coverage',epoch=epoch,n=len(records),sha=sha,update=update)
        ledger, pos = [],0
    atomic(root/'reader.pth',dict(identity=identity, reader=reader.state_dict(), spec=spec))
    reader_sha = file_sha256(root/'reader.pth')
    if args.full:
        atomic(root/'READER_READY.json',dict(identity=identity,reader_sha=reader_sha))
        return
    outer = heads[4]
    restore_task(model,outer['task'])
    if set(outer['fit']) & set(outer['held']) or digest_state(task_state(model))!=digest_state(outer['task']):
        raise RuntimeError('Outer model changed')
    # Randomize within the sealed outer set once so flip donors are neither twins nor batch singletons.
    order = shuffled(outer['held'],23275)
    names = [ds.samples[i].file_name for i in order]
    log(root,'outer_start',n=len(order),groups=len({g[i] for i in order}),reader_sha=reader_sha)
    result = evaluate(root,'outer',model,reader,device_copy(outer['dep']),images.order(order),names)
    atomic(root/'SCREEN.json',dict(identity=identity,reader_sha=reader_sha,**result))
    log(root,'screen_complete',n=result['n'],sha=result['hash'])


if __name__ == '__main__':
    import msvcrt
    p = argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--scan',type=Path,required=True)
    p.add_argument('--folds',type=Path)
    p.add_argument('--gate',type=Path)
    p.add_argument('--seed',type=int,default=20260806)
    p.add_argument('--batch',type=int,default=15)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--epochs',type=int,default=4)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--full',action='store_true')
    p.add_argument('--resume',action='store_true')
    args = p.parse_args()
    args.root.mkdir(parents=True,exist_ok=True)
    with (args.root/'foreground.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        run(args)
