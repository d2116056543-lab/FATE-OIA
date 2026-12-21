"""Throwaway real RGB throughput trials. Nothing trained here is exported."""
from __future__ import annotations

import gc
import time
import random
from pathlib import Path
import sys
import torch
from fate_oia.engine.ci26_base import (replay, make_base, BaseStep, seed_all, split_data,
                                       file_sha256, atomic, loader, log, digest_state)


def setup(opt):
    cfg = replay.load_config(opt['base'])
    cfg['counter_evidence'] = replay.load_config('configs/aie_reason_counter_evidence.yaml')
    cfg['backbone']['pretrained_weights'] = opt['backbone']
    if file_sha256(opt['backbone']) != opt['public_sha256']:
        raise ValueError('Wrong public weights')
    if opt['feature_cache'] or cfg['experiment']['feature_cache_enabled'] or not opt['image_only']:
        raise ValueError('Only direct RGB supported')
    if opt['eval_splits'] != ['test'] or opt['select'] != 'test_deploy_joint' or not opt['test_selected']:
        raise ValueError('Explicit internal test selection only')
    torch.set_num_threads(6)
    torch.set_float32_matmul_precision('high')
    ds, test = [replay.make_dataset(cfg, s) for s in ('train','test')]
    for data, count in [(ds,16082), (test,4572)]:
        if len(data) != count or data.missing_image or data.missing_reason:
            raise RuntimeError(data.audit())
    splits, manifest = split_data(ds, test, opt)
    return cfg, ds, test, splits, manifest


def trial(cfg, opt, data, builder, batch, seed):
    gc.collect()
    torch.cuda.empty_cache()
    seed_all(seed)
    model = make_base(cfg, opt)
    step = BaseStep(cfg, opt, model, seed, builder)
    torch.cuda.reset_peak_memory_stats()
    iterator = iter(data)
    times = []
    for i in range(5):
        torch.cuda.synchronize()
        start = time.perf_counter()
        batches = []
        x = next(iterator)
        for j in range(30//batch):
            batches.append({k:v[batch*j:batch*(j+1)] for k,v in x.items()})
        info = step.update(batches, 996+i, 4000)
        torch.cuda.synchronize()
        times.append(time.perf_counter()-start)
        if i == 3 and not info['cf_cases']:
            raise RuntimeError('No usable interventions in speed trial')
        if not all(v > 0 for v in info['gradients'].values()):
            raise RuntimeError(info['gradients'])
    return dict(batch=batch, accumulation=30//batch, updates_s=times, images_s=120/sum(times[1:]),
                peak_mib=torch.cuda.max_memory_reserved()/2**20, gradients=info['gradients'], loss=info['loss'])


def run(root):
    opt = replay.load_config('configs/vetra_ci26.yaml')
    seed = opt['seeds'][0]
    root.mkdir(parents=True, exist_ok=True)
    cfg, ds, test, splits, manifest = setup(opt)
    log(root, 'verified', device=torch.cuda.get_device_name(), counts={k:v['count'] for k,v in manifest['train'].items()},
        absent={k:v['missing_sides'] for k,v in manifest['train'].items()}, overlap=manifest['official_prefix_overlap'])
    builder = replay.AIEStructuredEvidenceBuilder(cfg['primary']['scene_predicates'], cfg['data']['bdd100k_root'])
    indices = random.Random(seed).sample(splits['B'],150)
    data = loader(ds, indices, cfg, 30, 0, seed)
    limit = torch.cuda.get_device_properties(0).total_memory * opt['max_memory_fraction'] / 2**20
    trials = []
    for batch in opt['speed_trials']:
        try:
            row = trial(cfg, opt, data, builder, batch, seed)
            log(root, 'trial', **row)
            if row['peak_mib'] < limit:
                trials.append(row)
            else:
                break
        except torch.cuda.OutOfMemoryError:
            log(root, 'oom_rejected', batch=batch)
            break
    if not trials:
        raise RuntimeError('No safe training configuration')
    best = max(trials, key=lambda r:r['images_s'])
    atomic(root/'speed.json', dict(best=best, safe_trials=trials, memory_limit_mib=limit,
                                   device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                                   signature=file_sha256('configs/vetra_ci26.yaml')))
    log(root, 'speed_selected', **best)


if __name__ == '__main__':
    run(Path(sys.argv[1]))
