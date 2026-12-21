"""Frozen training-side PCCD challenge. One preselected question, six measured for audit only."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from ci26_dmrf import context
from ci26_dmrf_trial import sample
from ci26_native_read import local_field
from ci26_pccd import measure
from ci26_transport import snapshot
from fate_oia.engine.ci26_base import atomic, digest_state, file_sha256, loader, prefix, task_state, truth
from fate_oia.engine.ci26_deploy import views
from fate_oia.models.ci26_policy import margin, start


def batches(files, seed):
    # A donor must be in the same fold as its recipient. Fit and score on disjoint sources.
    from sklearn.model_selection import GroupKFold
    groups = np.asarray([prefix(f) for f in files])
    rng = np.random.default_rng(seed)
    for fold, (_, rows) in enumerate(GroupKFold(5).split(groups, groups=groups)):
        if len(rows) < 2:
            raise ValueError('Not enough sources for five folds')
        for _ in range(100):
            sequence = rng.permutation(rows)
            pieces = np.array_split(sequence, (len(rows)+5)//6)
            if all(len(np.unique(groups[p])) > 1 for p in pieces):
                break
        else:
            raise ValueError('Unable to form within-fold donor batches')
        for part in pieces:
            yield fold, part


@torch.no_grad()
def run(root, dest, tag, count):
    if dest.exists() or root.resolve() in dest.resolve().parents or count not in (60, 300, 1500):
        raise ValueError('Choose a new side file and the preset image count')
    meta, sha, cfg, ds, splits, net, dep = snapshot(root, tag)
    initial = digest_state(task_state(net))
    seed = meta['seed']
    ids, names = sample(ds, splits, meta, 3000, 1500, 3000, 1002)
    files = names['route'][:count]
    reader = net.foundation.trunk.acquisition.reader
    dino = net.foundation.dino
    p = torch.linalg.qr(torch.randn(384, 48, generator=torch.Generator().manual_seed(seed+441))).Q.cuda()
    blank = local_field(dino, torch.zeros(1, 3, 360, 640))
    clock = time.monotonic()
    rows, seen, freq = [], 0, 0
    stream = list(batches(files, seed))
    # Group same-length minibatches into a single dataloader per size.
    for size in sorted({len(part) for _, part in stream}, reverse=True):
        parts = [(fold, part) for fold, part in stream if len(part) == size]
        seq = [ids['route'][i] for _, part in parts for i in part]
        for (fold, ix), cpu in zip(parts, loader(ds, seq, cfg, size, 0, seed)):
            if list(cpu['file_name']) != [files[i] for i in ix]:
                raise ValueError('Changed image membership')
            src = np.unique([prefix(files[i]) for i in ix], return_inverse=True)[1]
            x = cpu['image'].cuda()
            s = views(net, dict(image=x), dep, True)
            st = start(s)
            m = margin(s, st)
            if not torch.equal(m>=0, s['p0']>=s['tau']):
                raise ValueError('Margin sign changed')
            pack = measure(s, x, reader, dino, blank, m, torch.as_tensor(src, device=x.device), p, not seen)
            pack.update(z=st['z'], g=context(s, st['z'], p[:, :12]), y=truth(cpu),
                        fold=torch.full((size,), fold), order=torch.from_numpy(ix))
            row = {k:v.cpu().numpy() for k,v in pack.items()}
            row['donor'] = ix[row['donor']]
            rows.append(row)
            seen += len(ix)
            del pack, s, st
            if not freq or seen >= freq or seen == count:
                peak = torch.cuda.max_memory_reserved()//2**20
                print('PCCD', seen, count, round(time.monotonic()-clock, 1), peak, flush=True)
                freq += 60 if count < 1500 else 150
                if peak > 9000:
                    raise RuntimeError('Side probe memory guard')
    ix = np.concatenate([r['order'] for r in rows]).argsort()
    table = {k:np.concatenate([r[k] for r in rows])[ix] for k in rows[0]}
    if seen != count or not np.array_equal(table['order'], np.arange(count)):
        raise ValueError('Incomplete sample')
    if not all(np.isfinite(v).all() for v in table.values()) or digest_state(task_state(net)) != initial:
        raise ValueError('Invalid measurements or primary drift')
    from ci26_pccd_score import evaluate
    with threadpool_limits(limits=1):
        results = evaluate(table, files, seed)
    paths = [Path(__file__), *(Path(__file__).with_name('ci26_'+k+'.py') for k in
             ('pccd', 'pccd_score', 'csr', 'dmrf', 'dmrf_trial', 'transport', 'factor_strength', 'factor_bank',
              'native_read', 'net_gate', 'calibration_cross'))]
    atomic(dest, dict(identity=meta['identity'], base=sha, calibration=dep['hash'], tag=tag, seed=seed,
           names=files, inputs={p.name:file_sha256(p) for p in paths}, seconds=time.monotonic()-clock,
           peak_mib=torch.cuda.max_memory_reserved()//2**20, results=results,
           scope='Five disjoint source folds on seen training RGB. Primary not held out. Two extra DINO '
                 'encodes per query, six groups plus background controls evaluated only for diagnosis. '
                 'Fixed pre-read choice; no test fit, no image feature file, not a trained adaptive policy.'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for arg in ('root', 'dest'):
        parser.add_argument(arg, type=Path)
    parser.add_argument('tag')
    parser.add_argument('count', type=int)
    run(**vars(parser.parse_args()))
