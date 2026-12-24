"""Independent direct-image Replay fits for error supervision and outer screening."""
from __future__ import annotations

import argparse
import gc
import itertools
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from fate_oia.engine.ci26_base import (BaseStep, OrderedImages, atomic, digest_state, file_sha256,
    load, log, make_base, object_sha256, replay, seed_all, task_state)
from fate_oia.engine.ci26_deploy import collect_calibration
from fate_oia.engine.ci27_data import data, load_plan, split_indices
from fate_oia.engine.train_ci26 import check_batch_names, shuffled, source_id, verify_space


def train_one(root, f, cfg, opt, ds, builder, images, groups, split, args, identity):
    final = root / ('primary_%d.pth' % f)
    if final.exists():
        if load(final)['identity'] != identity:
            raise ValueError('Incompatible primary')
        return
    fit, cal, held = split_indices(groups, split, f)
    steps = math.ceil(len(fit) / 30)
    seed = args.seed
    seed_all(seed)
    model = make_base(cfg, opt)
    estimator = BaseStep(cfg, opt, model, seed, builder)
    latest = root / 'fold_latest.pth'
    epoch, offset, step = 1, 0, 0
    if latest.exists():
        ck = load(latest)
        if ck['identity'] != identity or ck['fold'] > f:
            raise RuntimeError('Resume mismatch')
        if ck['fold'] == f:
            estimator.restore(ck['train'])
            epoch, offset, step = ck['epoch'], ck['offset'], ck['step']
            log(root, 'resumed', fold=f, epoch=epoch, seen=offset, step=step)
        del ck
    log(root, 'fit_start', fold=f, n=len(fit), groups=len({groups[i] for i in fit}),
        held=len(held), cal=len(cal), task=digest_state(task_state(model)), steps=steps)
    while epoch <= args.epochs:
        order = shuffled(fit, seed + epoch)
        names = [ds.samples[i].file_name for i in order]
        if len(set(names)) != len(fit) or step != (epoch-1)*steps + math.ceil(offset/30):
            raise ValueError('Coverage drift')
        stream = iter(images.order(order[offset:]))
        while offset < len(order):
            batches = list(itertools.islice(stream, 30//args.batch))
            n = check_batch_names(batches, names, offset)
            report = estimator.update(batches, step, 12*steps)
            step += 1
            offset += n
            if not math.isfinite(report['loss']):
                raise FloatingPointError('Nonfinite primary loss')
            if step <= 2 or step % 20 == 0 or offset == len(order):
                log(root, 'primary_update', fold=f, epoch=epoch, seen=offset, planned=len(fit), step=step,
                    loss=report['loss'], grad=report['total_grad'], cf=report['schedule']['cf'],
                    peak_mib=torch.cuda.max_memory_reserved()//2**20)
            if step == 1 or step % 50 == 0 or offset == len(order):
                verify_space(root, opt)
                atomic(latest, dict(identity=identity, fold=f, epoch=epoch, step=step,
                                    offset=offset, train=estimator.snapshot()))
        if next(stream, None) is not None or step != epoch * steps:
            raise RuntimeError('Incomplete training pass')
        log(root, 'fit_coverage', fold=f, epoch=epoch, unique=offset, order=object_sha256(names))
        epoch, offset = epoch+1, 0
    log(root, 'calibration_start', fold=f, count=len(cal))
    cal_names = [ds.samples[i].file_name for i in cal]
    def checked_calibration():
        pos = 0
        for batch in images.order(cal):
            pos += check_batch_names([batch], cal_names, pos)
            yield batch
        if pos != len(cal):
            raise ValueError('Missing calibration images')
    dep = collect_calibration(model, checked_calibration(), cfg, opt)
    atomic(final, dict(identity=identity, fold=f, task=task_state(model), dep=dep, fit=fit,
                       calibration=cal, held=held, epoch=args.epochs))
    log(root, 'primary_ready', fold=f, sha256=file_sha256(final), calibration=dep['hash'],
        held_count=len(held), calibration_disjoint=not bool(set(cal) & set(held)))


def run(args):
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    cfg, opt, ds, _ = data()
    g, ids = load_plan(args.scan, ds, args.full)
    if args.batch not in (6, 10, 15, 30) or not 1 <= args.epochs <= 12:
        raise ValueError('Invalid clock or batch')
    spec = dict(source=source_id(), seed=args.seed, batch=args.batch, accumulation=30//args.batch,
                data_sha256=file_sha256(args.scan), epochs=args.epochs, schedule_horizon=12,
                full=args.full, official_test_scored=False, task_init='random', feature_cache=False,
                backbone=opt['public_sha256'], device=torch.cuda.get_device_name(),
                folds=4, outer_images=int((ids<0).sum()), fit_images=int((ids>=0).sum()))
    identity = object_sha256(spec)
    manifest = root/'manifest.json'
    if manifest.exists():
        if not args.resume or json.loads(manifest.read_bytes())['identity'] != identity:
            raise RuntimeError('Run already exists or source changed')
    elif args.resume:
        raise RuntimeError('Nothing to resume')
    if (root/'FOLDS_READY.json').exists():
        raise RuntimeError('Already complete')
    atomic(manifest, dict(identity=identity, **spec))
    log(root, 'protocol', **spec)
    builder = replay.AIEStructuredEvidenceBuilder(cfg['primary']['scene_predicates'], cfg['data']['bdd100k_root'])
    if not builder.index.label_map or not builder.index.drivable_map:
        raise RuntimeError('Spatial supervision not available')
    images = OrderedImages(ds, cfg, args.batch, args.workers, args.seed)
    folds = list(range(4 if args.full else 5))
    for f in folds:
        train_one(root, f, cfg, opt, ds, builder, images, g, ids, args, identity)
        gc.collect()
        torch.cuda.empty_cache()
    files = {str(f):file_sha256(root/('primary_%d.pth'%f)) for f in folds}
    atomic(root/'FOLDS_READY.json', dict(identity=identity, files=files))
    log(root, 'folds_complete', files=files)


if __name__ == '__main__':
    import msvcrt
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--scan', type=Path, required=True)
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--seed', type=int, default=20260806)
    p.add_argument('--batch', type=int, default=15)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--full', action='store_true')
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    with (args.root/'foreground.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        run(args)
