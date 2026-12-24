"""Source- and exact-image-disjoint cross-fitting plan. No image tensors are saved."""
from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from fate_oia.engine.ci26_base import atomic, file_sha256, make_base, move, object_sha256, prefix, replay, seed_all
from fate_oia.engine.ci26_bench import setup
from fate_oia.engine.ci26_online import configure


def data():
    opt = replay.load_config('configs/vetra_ci26.yaml')
    opt['repair'] = replay.load_config('configs/ci26_repair.yaml')
    cfg, ds, test, _, _ = setup(opt)
    configure(cfg, opt)
    return cfg, opt, ds, test


def stable(key):
    return hashlib.sha256(('ci27-v1:' + key).encode()).hexdigest()


def groups(names, hashes):
    if len(names) != len(hashes) or len(set(names)) != len(names):
        raise ValueError('Duplicate name or missing hash')
    parent = {prefix(n): prefix(n) for n in names}
    def find(x):
        while x != parent[x]:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    seen = {}
    for n, sha in zip(names, hashes):
        a = find(prefix(n))
        b = find(seen.setdefault(sha, a))
        parent[max(a, b)] = min(a, b)
    return [find(prefix(n)) for n in names]


def plan(g, full=False):
    keys = sorted(set(g), key=stable)
    outer = set() if full else set(keys[:round(len(keys) * .2)])
    remaining = [x for x in keys if x not in outer]
    fold = {x: i % 4 for i, x in enumerate(remaining)}
    ids = np.array([fold.get(x, -1) for x in g])
    if set(ids) != ({0, 1, 2, 3} if full else {-1, 0, 1, 2, 3}):
        raise ValueError('Missing split')
    return ids


def split_indices(g, ids, fold):
    fit = np.flatnonzero((ids >= 0) & (ids != fold)).tolist()
    held = np.flatnonzero(ids == fold).tolist() if fold < 4 else np.flatnonzero(ids < 0).tolist()
    keys = sorted({g[i] for i in fit}, key=lambda k: stable('cal:' + k))
    cal = set(keys[:round(len(keys) * .1)])
    calibration = [i for i in fit if g[i] in cal]
    if {g[i] for i in fit} & {g[i] for i in held} or not calibration:
        raise ValueError('Contaminated or empty cross-fit')
    return fit, calibration, held


def load_plan(path, ds, full=False):
    rows = json.loads(Path(path).read_bytes())
    names = [x.file_name for x in ds.samples]
    if rows['names'] != names or len(names) != 16082 or len(rows['hashes']) != len(names):
        raise ValueError('Data membership or order changed')
    if rows['labels'] != object_sha256([s.action + s.reason for s in ds.samples]):
        raise ValueError('Labels changed')
    g = groups(names, rows['hashes'])
    return g, plan(g, full)


def scan(root):
    import torch
    cfg, opt, ds, test = data()
    root.mkdir(parents=True, exist_ok=True)
    if (root / 'data.json').exists():
        raise FileExistsError(root)
    seed_all(opt['seeds'][0])
    print('DATASET_OK', len(ds), len(test), 'PUBLIC_DINO_SHA_OK', torch.cuda.get_device_name(), flush=True)
    names = [s.file_name for s in ds.samples]
    with ThreadPoolExecutor(max_workers=6) as pool:
        digests = list(pool.map(file_sha256, [s.image_path for s in ds.samples + test.samples]))
    hashes = digests[:len(ds)]
    g = groups(names, hashes)
    ids = plan(g)
    y = np.array([s.action + s.reason for s in ds.samples])
    out = {'groups': len(set(g)), 'train': len(ds), 'test': len(test), 'unique_train_bytes': len(set(hashes)),
           'official_identical_files': len(set(hashes) & set(digests[len(ds):])),
           'official_prefix_overlap': len(set(map(prefix, names)) & {prefix(s.file_name) for s in test.samples}),
           'folds': []}
    for f in range(5):
        fit, cal, held = split_indices(g, ids, f)
        if set(hashes[i] for i in fit) & set(hashes[i] for i in held):
            raise ValueError('Duplicate image across folds')
        out['folds'].append(dict(fold=f, fit=len(fit), calibration=len(cal), held=len(held),
                                 held_groups=len({g[i] for i in held}), positives=y[held].sum(0).astype(int).tolist()))
    print('SPLIT_OK', json.dumps(out), flush=True)
    builder = replay.AIEStructuredEvidenceBuilder(cfg['primary']['scene_predicates'], cfg['data']['bdd100k_root'])
    if not builder.index.label_map or not builder.index.drivable_map:
        raise RuntimeError('No real spatial supervision')
    model = make_base(cfg, opt).eval()
    cpu = replay.collate([ds[i] for i in np.flatnonzero(ids == 0)[:6]])
    structured = builder.build(cpu['file_name'], device=torch.device('cuda'))
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        result = model(move(cpu)['image'], action_scale=1., reason_scale=.6)
    shapes = {k:list(result[k].shape) for k in ('patch_tokens_by_layer_raw', 'label_attention',
              'predicate_attention','predicate_probs','action_logits_final','reason_logits_final')}
    if shapes['patch_tokens_by_layer_raw'] != [6, 3, 3600, 384] or not all(torch.isfinite(result[k]).all() for k in shapes):
        raise RuntimeError(shapes)
    out.update(shapes=shapes, supervision=list(structured['predicate_map_target'].shape),
               public_sha256=opt['public_sha256'], test_names_sha256=object_sha256([s.file_name for s in test.samples]),
               visual_cache=False, task_init='random', gpu=torch.cuda.get_device_name())
    atomic(root / 'data.json', dict(names=names, hashes=hashes, labels=object_sha256([s.action+s.reason for s in ds.samples]),
                                    test_hashes=digests[len(ds):], **out))
    atomic(root / 'preflight.json', out)
    print('RGB_OK', shapes, out['supervision'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    scan(p.parse_args().root)
