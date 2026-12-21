"""Read unused mirrored reason paths without adding a backbone pass to two-view inference."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from ci26_calibration_cross import locked_pairs, direction
from ci26_path_audit import partners
from ci26_transport import snapshot
from ci26_twin import ARMS, MIRROR, propose, request
from fate_oia.engine.ci26_base import (atomic, digest_state, file_sha256, loader, prefix,
                                      remap_horizontal_flip_actions, task_state, truth)
from fate_oia.engine.ci26_deploy import deploy, metrics, NAMES
from fate_oia.engine.ci26_eval import paired


def collect(x):
    v = x['reason_logits_visual_primary'].float()
    b = x['reason_logits_primary'].float()
    f = x['reason_logits_final'].float()
    av = x['action_visual_logits_primary'].float()
    ap = x['action_logits_primary'].float()
    az = x['action_logits_final'].float()
    # Reconstruct exact (including finite precision and any cap) increments.
    parts = torch.stack([torch.cat((av,v), 1), torch.cat((ap-av,b-v), 1),
                         torch.cat((az-ap,f-b), 1)], 1)
    target = torch.cat((az, f), 1)
    torch.testing.assert_close(parts.sum(1), target, atol=5.e-6, rtol=1.e-6)
    return parts, target


def evaluate(data, names, seed):
    source = np.array([prefix(f) for f in names])
    n = len(names)
    y = data.pop('y').astype(bool)
    m = data['m']
    old = m>=0
    fold = np.full(n, -1)
    pred = {k:old.copy() for k in ARMS}
    delta = {k:np.zeros_like(m) for k in ARMS}
    budgets = {k:np.zeros_like(old) for k in ARMS}
    data['donor'] = np.full((n,25), -1, dtype=int)
    groups, choices = np.zeros(6, dtype=int), np.zeros(3, dtype=int)
    for i, (fit, rows) in enumerate(GroupKFold(5).split(source, groups=source)):
        fold[rows] = i
        data['donor'][rows] = rows[partners(m[rows], source[rows])]
        result = propose(data, fit, rows, y[fit], source)
        granted, select = request(result['live']['value'])
        groups += np.bincount(select[0][select[2]], minlength=6)
        choices += np.bincount(granted.sum(1), minlength=3)
        for arm, record in result.items():
            change, _ = request(record['value'])
            fixed, _ = request(record['value'], select)
            if np.any(change & ~record['accepted']) or np.any(change[:,:4].sum(1)>1) or np.any(change[:,4:].sum(1)>1):
                raise ValueError('Grant exceeded')
            budgets[arm][rows] = fixed
            pred[arm][rows] ^= change
            delta[arm][rows] = record['delta']
    if (fold<0).any() or np.any(source[data['donor']]==source[:,None]) or np.any(fold[data['donor']]!=fold[:,None]):
        raise ValueError('Unsafe donor assignment')
    if not np.array_equal(old ^ budgets['live'], pred['live']) or not np.array_equal(old, pred['null']):
        raise ValueError('Invalid fixed policy or null update')
    pred.update({'fixed_'+k: old ^ budgets[k] for k in ARMS if k not in ('live', 'null')})
    pred['zero'] = old
    # A naive average is a context-free, non-sparse reference, not an active reader.
    mirror_z = data['flipped'].sum(1)[:, MIRROR]
    fixed = m.copy()
    fixed[:,4:] += .25*(mirror_z[:,4:]-data['z'][:,4:])
    pred['static_reason'] = fixed>=0
    scores, diag = {}, {}
    for key, b in pred.items():
        rec = metrics(y, b)
        for label, sl in [('act', slice(4)), ('exp', slice(4,None))]:
            gt = y[:,sl]
            add, drop = (b & ~old)[:,sl], (old & ~b)[:,sl]
            counts = np.stack((add & gt, add & ~gt, drop & ~gt, drop & gt)).sum(1).T
            rec[label+'_by_class'] = counts.tolist()
            rec[label] = counts.sum(0).tolist()
        scores[key] = rec
        print(key, *(round(rec[k], 6) for k in NAMES), rec['act'], rec['exp'], flush=True)
    for name, sl in [('act', slice(4)), ('exp', slice(4,None))]:
        pairs = locked_pairs(m[:,sl], source, fold)
        diag[name] = {k:direction(y[:,sl], value[:,sl], pairs) for k,value in delta.items()}
    return dict(scores=scores, intervals=paired(y,pred,source,2000,seed), direction=diag,
                selected=groups.tolist(), changes=choices.tolist(), sources=len(set(source)),
                folds=np.bincount(fold).tolist(), permutation=MIRROR.tolist())


@torch.no_grad()
def run(root, ref, dest, small=False):
    if dest.exists() or root.resolve() in dest.resolve().parents:
        raise ValueError('Use fresh external file')
    before = json.loads(ref.read_bytes())
    meta, sha, cfg, ds, splits, net, dep = snapshot(root, before['tag'])
    if (sha, meta['identity'], dep['hash']) != (before['base'], before['identity'], before['calibration']):
        raise ValueError('Wrong frozen model')
    initial = digest_state(task_state(net))
    files = before['names'][:120 if small else 3600]
    byname = {ds.samples[i].file_name:i for i in splits['B']}
    ids = [byname[k] for k in files]
    if len(ids)!=len(set(ids)) or len(ids)!=(120 if small else 3600):
        raise ValueError('Wrong training data')
    rows, names = [], []
    clock = time.monotonic()
    for cpu in loader(ds, ids, cfg, 6, 0, meta['seed']):
        x = cpu['image'].cuda()
        names.extend(cpu['file_name'])
        with torch.autocast('cuda',dtype=torch.bfloat16):
            other, mirrored = collect(net(x.flip(-1), action_scale=1., reason_scale=.6))
            original, raw = collect(net(x, action_scale=1., reason_scale=.6))
        p = deploy(raw, remap_horizontal_flip_actions(mirrored[:,:4]), dep)
        z = torch.cat([torch.logit(p[:,:4].clamp(1.e-12, 1-1.e-12)),raw[:,4:].double()], 1)
        m = z-torch.logit(dep['tau'])
        if not torch.equal(m>=0, p>=dep['tau']):
            raise ValueError('Boundary changed')
        row = dict(m=m, z=z, original=original, flipped=other, y=truth(cpu))
        rows.append({k:v.cpu().numpy() for k,v in row.items()})
        if len(names)%300==0 or len(names)==len(ids):
            print('TWIN', len(names), round(time.monotonic()-clock,1), torch.cuda.max_memory_reserved()//2**20,flush=True)
    table = {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    if names != files or digest_state(task_state(net)) != initial or not all(np.isfinite(x).all() for x in table.values()):
        raise ValueError('Row mismatch, task drift or invalid input')
    with threadpool_limits(limits=1):
        result = evaluate(table, files, meta['seed'])
    if not small:
        for key in ('TP','FP','FN'):
            np.testing.assert_array_equal(result['scores']['zero'][key],before['results']['scores']['live'][key])
    paths = [Path(__file__), *(Path(__file__).with_name('ci26_'+k+'.py') for k in
             ('twin','factor_bank','calibration_cross','transport','net_gate','path_audit'))]
    atomic(dest,dict(identity=meta['identity'], base=sha, tag=before['tag'], calibration=dep['hash'], names=files,
           inputs={p.name:file_sha256(p) for p in paths}, reference=file_sha256(ref), results=result,
           seconds=time.monotonic()-clock, scope='Training RGB only, primary saw rows. Diagnostic using existing '
           'two views: selective post-read writing, not pre-read savings. Other than static_reason, at most one '
           'action and one related reason edit per image. Fixed means locked live output pair. Submodels '
           'without private/grammar are independently refit. Donor per label conditional on margin; intervals '
           'conditional on assignment and fitted OOF models. No test fitting or threshold adjustment.'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for arg in ('root','ref','dest'):
        parser.add_argument(arg,type=Path)
    parser.add_argument('--small',action='store_true')
    run(**vars(parser.parse_args()))
