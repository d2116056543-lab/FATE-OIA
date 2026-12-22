"""Replay a short window from a sealed base checkpoint, writing no training state."""
import argparse
import itertools
import json
import traceback
import warnings
from pathlib import Path

import torch

from fate_oia.engine.train_ci26 import (BaseStep, check_batch_names, file_sha256, get_best,
    loader, make_base, object_sha256, replay, seed_all, setup, shuffled, source_id)


def repair_scope(tree, source):
    def hashes(base):
        files = [p for folder in ('fate_oia','configs','tests') for p in (base/folder).rglob('*')
                 if p.suffix in ('.py','.yaml','.json')]+[base/'vision_transformer.py',base/'utils.py']
        return {p.relative_to(base).as_posix():file_sha256(p) for p in files}
    old,new = hashes(tree.resolve()),hashes(Path.cwd())
    if object_sha256(old)!=source or object_sha256(new)!=source_id() or set(old)!=set(new):
        raise ValueError('Parent or current source mismatch')
    changed = {k:new[k] for k in new if old[k]!=new[k]}
    if changed!={
        'fate_oia/engine/ci26_joint.py':'6022360ca1b68347ada3ee53ff31135f2abc0688e60d439cc1f5ceabba474296',
        'fate_oia/models/ci26_scene.py':'fbf01199b7b4a46422ad34e778b1cdfb3877152775d82d9846edd81df21d2a4c',
        'tests/test_ci26_joint.py':'e69408edd368f480b4d962d83ff449b55bd01f7eba64617aad338c59a5dd095e'}:
        raise ValueError(('Unreviewed source changes',changed))
    return changed


def replay_window(root, limit, expected, log, inspect=False, parent_tree=None):
    meta = json.loads((root/'manifest.json').read_bytes())
    changed = repair_scope(parent_tree,meta['source']) if parent_tree else {}
    if (not changed and source_id()!=meta['source']) or file_sha256(root/'checkpoint_latest.pth')!=expected:
        raise ValueError('Wrong source or checkpoint')
    ck = get_best(root,'checkpoint_latest.pth',meta['identity'])
    opt,seed = meta['config'],meta['seed']
    cfg,ds,_,splits,manifest = setup(opt)
    if ck['stage']!='base' or meta['split_sha']!=object_sha256(manifest):
        raise ValueError('Unexpected stage or dataset')
    seed_all(seed)
    model = make_base(cfg,opt)
    builder = replay.AIEStructuredEvidenceBuilder(cfg['primary']['scene_predicates'],cfg['data']['bdd100k_root'])
    step = BaseStep(cfg,opt,model,seed,builder)
    step.restore(ck['training'])
    ix = shuffled(splits['B'],seed+ck['epoch'])[ck['offset']:]
    ix = ix[:limit*meta['batch']*meta['accum']]
    names = [ds.samples[i].file_name for i in ix]
    batches = iter(loader(ds,ix,cfg,meta['batch'],0,seed))
    seen = 0
    def report(**row):
        print(json.dumps(row,allow_nan=False),flush=True)
        log.write(json.dumps(row,allow_nan=False)+'\n')
        log.flush()
    if inspect:
        from fate_oia.engine import ci26_joint
        original_start = ci26_joint.start
        def check(s):
            st = original_start(s)
            raw = s['original']
            bad = ~torch.isfinite(st['z'])
            if bad.any():
                if not torch.isfinite(raw).all() or not torch.equal(raw.sigmoid(),s['p0']):
                    raise RuntimeError('Unexpected joint inputs')
                report(nonfinite_at_start=u+1,index=bad.nonzero().tolist(),raw=raw[bad].tolist(),
                       p=s['p0'][bad].tolist(),dtype=str(s['p0'].dtype))
            return st
        ci26_joint.start = check
    report(checkpoint=expected,epoch=ck['epoch'],offset=ck['offset'],update=ck['update'],source=meta['source'],
           actual_source=source_id(),changed=changed)
    for i in range(limit):
        batch = list(itertools.islice(batches,meta['accum']))
        n = check_batch_names(batch,names,seen)
        u = ck['update']+i
        report(start=u+1,names=names[seen:seen+n])
        with warnings.catch_warnings(record=True) as caught:
            try:
                with torch.autograd.set_detect_anomaly(not inspect,check_nan=True):
                    out = step.update(batch,u,meta['scheduled_updates'])
            except Exception:
                bad = [name for name,p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
                report(failed=u+1,error=traceback.format_exc(),warnings=[str(w.message) for w in caught],bad=bad)
                raise
        seen += n
        report(finite=u+1,loss=out['loss'],gradient=out['total_grad'],groups=out['gradients'])
    if file_sha256(root/'checkpoint_latest.pth')!=expected:
        raise RuntimeError('Checkpoint changed during diagnostic')
    report(verified=limit,checkpoint=expected)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('expected')
    p.add_argument('output',type=Path)
    p.add_argument('--steps',type=int,default=5)
    p.add_argument('--inspect',action='store_true')
    p.add_argument('--parent-tree',type=Path)
    args=p.parse_args()
    if args.inspect and args.parent_tree:
        p.error('Inspect is for the original fault only')
    if args.output.resolve().parent!=args.root.resolve().parent or not 1<=args.steps<=10:
        raise ValueError('Short diagnostic outside run required')
    with args.output.open('x',encoding='utf8') as log:
        replay_window(args.root,args.steps,args.expected,log,args.inspect,args.parent_tree)
