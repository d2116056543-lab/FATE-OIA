"""Read training calibration RGB only; freeze class cuts before scoring stored test predictions."""
import argparse
from pathlib import Path

import numpy as np
import torch

from ci26_cut_guard import nested, optimize, scores
from ci26_transport import snapshot
from fate_oia.engine.ci26_base import atomic, file_sha256, loader, prefix, truth, object_sha256
from fate_oia.engine.ci26_deploy import folds, thresholds


def original(p, y, groups, prior):
    cuts = np.empty_like(p, dtype=np.float32)
    for train, hold in folds(groups):
        cuts[hold] = thresholds(p[train], y[train])
    m, o = scores(y, p >= prior)
    for alpha in np.arange(.05, 1.001, .05):
        a, b = scores(y, p >= (prior*(1-alpha) + cuts*alpha))
        if a >= m+.001 and b >= o:
            break
    else:
        alpha = 0.
    return prior*(1-alpha) + thresholds(p, y)*alpha, float(alpha)


def counts(p, y, cuts):
    b = p >= cuts
    return dict(f1=scores(y, b), tp=(b & y).sum(0).tolist(), fp=(b & ~y).sum(0).tolist(),
                fn=(~b & y).sum(0).tolist())


@torch.no_grad()
def run(root, dest, tag):
    if dest.exists() or root.resolve() in dest.resolve().parents:
        raise ValueError('Use a fresh output away from the checkpoint')
    m, sha, cfg, ds, splits, net, dep = snapshot(root, tag)
    ids = splits['C']
    keys = ('reason_logits_visual_primary', 'predicate_reason_delta_primary',
            'reason_logits_primary', 'reason_delta', 'reason_logits_final')
    rows, names, targets = [], [], []
    for cpu in loader(ds, ids, cfg, m['batch'], 0, m['seed']):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out = net(cpu['image'].cuda(), action_scale=1., reason_scale=.6)
            v, d, a, r, z = [out[k] for k in keys]
            torch.testing.assert_close(v+d, a, rtol=0, atol=0)
            torch.testing.assert_close(a+r, z, rtol=0, atol=0)
            rows.append(torch.stack([x.float() for x in (v,d,a,r,z,z.float().sigmoid())], 1).cpu())
        del out
        names.extend(cpu['file_name'])
        targets.append(truth(cpu)[:,4:])
        if not len(names)%300 or len(names)==len(ids):
            print(tag, len(names), len(ids), torch.cuda.max_memory_reserved()//2**20, flush=True)
    if names != [ds.samples[i].file_name for i in ids] or len(set(names)) != 1625:
        raise ValueError('Not the original calibration split')
    groups = np.asarray([prefix(n) for n in names])
    y = torch.cat(targets).numpy().astype(bool)
    v,d,a,r,z,p = torch.cat(rows).numpy().transpose(1,0,2)
    prior = np.asarray(cfg['stage_c']['reason_threshold_prior'])
    old = dep['tau'][4:].cpu().numpy()
    replay, alpha = original(p, y, groups, prior)
    np.testing.assert_allclose(replay, old, atol=1.e-7, rtol=0)
    if abs(alpha-float(dep['alpha'])) > 1.e-8:
        raise ValueError('Official reason mixing no longer matches')
    new = optimize(p,y,groups,prior)
    outer, f = nested(p,y,groups,prior)
    baseline = np.empty_like(outer)
    for j in np.unique(f):
        fit = f != j
        baseline[~fit] = original(p[fit], y[fit], groups[fit], prior)[0]
    results = dict(anchor=counts(p,y,prior), original=counts(p,y,old), guard=counts(p,y,new['cuts']),
                   nested_original=counts(p,y,baseline), nested_guard=counts(p,y,outer))
    print('F1', {k:s['f1'] for k,s in results.items()}, flush=True)
    stats = {}
    for name,x in zip(keys,(v,d,a,r,z)):
        stats[name] = {key:((x.astype(float)*mask).sum(0)/mask.sum(0).clip(min=1)).tolist()
                       for key,mask in [('pos', y), ('neg', ~y)]}
    for name,x in [('visual', v), ('primary', a), ('final', z)]:
        stats[name] = counts(x,y,np.log(old/(1-old)))
    paths = [Path(__file__),Path(__file__).with_name('ci26_cut_guard.py')]
    atomic(dest,dict(tag=tag, base=sha, identity=m['identity'], calibration=dep['hash'],
                     inputs={path.name:file_sha256(path) for path in paths},
                     rows=len(y), positives=y.sum(0).tolist(), groups=len(set(groups)),
                     order=object_sha256(names), old=old.tolist(), alpha=alpha, prior=prior.tolist(),
                     new=new['cuts'].tolist(), selected=new['selected'].tolist(),
                     folds=np.bincount(f).tolist(), results=results, stages=stats,
                     scope='Training calibration only. Main network saw the images. Nested outer '
                           'folds isolate threshold fitting and selection, not backbone fitting.'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('dest',type=Path)
    parser.add_argument('tag')
    run(**vars(parser.parse_args()))
