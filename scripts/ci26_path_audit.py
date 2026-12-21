"""Inspect the image-specific part of each pre-acquisition correction on actual RGB rows."""
import argparse
from pathlib import Path
import random
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from ci26_risk_shift import cells, profile
from ci26_transport import snapshot
from fate_oia.engine.ci26_base import (atomic, digest_state, file_sha256, loader, prefix,
                                      remap_horizontal_flip_actions, task_state, truth)
from fate_oia.engine.ci26_deploy import deploy, metrics, NAMES
from fate_oia.engine.ci26_eval import paired
from fate_oia.engine.ci26_learn import reader_splits


def partners(before, groups):
    # Match on only the matching pre-branch logit. Never match on labels or downstream outcomes.
    n, d = before.shape
    match = np.empty((n, d), dtype=int)
    for j in range(d):
        order = before[:, j].argsort(kind='stable')
        # Among the first max_group_size+1 sorted neighbours on both sides there
        # must be a nearest different-source donor unless all rows share a source.
        width = np.unique(groups, return_counts=True)[1].max() + 1
        ix = np.arange(n)[:, None]+np.arange(-width, width+1)
        other = order[np.clip(ix, 0, n-1)]
        dist = abs(before[order, j, None]-before[other, j])
        dist[groups[order, None]==groups[other]] = np.inf
        if not np.isfinite(dist.min(1)).all():
            raise ValueError('No eligible different-source donor')
        match[order, j] = other[np.arange(n), dist.argmin(1)]
    if np.any(groups[match]==groups[:, None]):
        raise ValueError('Donor overlap')
    return match


def audit(data, groups, dep, seed):
    y = data['y'].astype(bool)
    z, flip, gate = (data[k] for k in ('z', 'flip', 'gate'))
    tau = dep['tau'].cpu().numpy()
    def score(original):
        return deploy(torch.as_tensor(original, device='cuda'), torch.as_tensor(flip, device='cuda'), dep).cpu().numpy()
    p0 = score(z)
    if not np.isfinite(p0).all():
        raise ValueError('Invalid probability')
    old = p0>=tau
    table = cells(y, p0, tau)[0]
    branches = dict(action_local=(slice(4), data['primary'], z[:, :4]-data['primary']),
                    action_reason=(slice(4), data['visual'], data['reason_input']-data['visual']),
                    reason_private=(slice(4, None), data['reason_base'], z[:, 4:]-data['reason_base']),
                    reason_grammar=(slice(4, None), data['reason_visual'], data['reason_base']-data['reason_visual']))
    scores, diagnostics = {}, {}
    predictions = {'live':old}
    def calculate(key, p):
        b = p>=tau
        predictions[key] = b
        rec = metrics(y,b)
        for label, sl in (('act',slice(4)),('exp',slice(4,None))):
            add, drop = (b&~old)[:, sl], (old&~b)[:, sl]
            gt = y[:, sl]
            edits = np.stack((add & gt, add & ~gt, drop & ~gt, drop & gt)).sum(1).T
            rec[label+'_by_class'] = edits.tolist()
            rec[label] = edits.sum(0).tolist()
            loss = lambda v: -np.log(np.where(y, v, 1-v).clip(1.e-12))
            g = (loss(p)-loss(p0))[:, sl]
            rec[label+'_live_advantage'] = float(g.mean())
        scores[key] = rec
        print(key, *(round(rec[k],6) for k in NAMES), rec['act'], rec['exp'], flush=True)
    calculate('live', p0)
    for name, (sl, before, delta) in branches.items():
        ix = partners(before, groups)
        if name=='action_reason':
            # Hold the recipient visual logit fixed. Only the other path is transplanted.
            alt = np.take_along_axis(data['reason_input'], ix, axis=0)-before
        else:
            alt = np.take_along_axis(delta, ix, axis=0)
        weight = (1.-gate) if name=='action_reason' else 1.
        observed = weight*delta
        out = {}
        for mode, substitute in (('removed', 0.), ('donor', alt), ('self', delta)):
            # Controlled direct effects at fixed mirror logits and other branches.
            edited = z.copy()
            edited[:,sl] += weight*(substitute-delta)
            if mode=='self':
                if not np.array_equal(edited, z):
                    raise ValueError('Failed self substitution')
                continue
            prob = score(edited)
            calculate(name+'_'+mode, prob)
            out[mode] = (prob[:, sl]>=tau[sl]) != old[:, sl]
        matched = abs(before-np.take_along_axis(before, ix, axis=0))
        diagnostics[name] = dict(mean_abs=np.abs(observed).mean(0).tolist(),
            donor_difference=np.abs(weight*(delta-alt)).mean(0).tolist(),
            pre_abs_gap=matched.mean(0).tolist(), pre_gap_p95=np.quantile(matched,.95,axis=0).tolist(),
            removed_flips=out['removed'].sum(0).tolist(), donor_flips=out['donor'].sum(0).tolist())
    for k in ('no_action_prior', 'no_predicate_prior', 'neither_prior'):
        other = z.copy()
        other[:, 4:] = data[k]
        calculate(k,score(other))
    ci = paired(y,predictions,groups,2000,seed)
    return dict(scores=scores, diagnostics=diagnostics, intervals=ci, gate=gate.mean(0).tolist(),
                gate_saturated=((gate<.105)|(gate>.895)).mean(0).tolist(), risk=profile(table))


@torch.no_grad()
def run(root, dest, tag, small=False):
    if dest.exists() or root.resolve() in dest.resolve().parents:
        raise ValueError('Need a new side path')
    m,sha,cfg,ds,splits,net,dep = snapshot(root,tag)
    initial = digest_state(task_state(net))
    rng = random.Random(m['seed']+4180)
    roles = reader_splits(ds,splits,m['config']['repair'])
    ids = sum([rng.sample(roles[k],1200) for k in ('proposal','approval','route')], [])
    if small:
        ids = ids[:36]
    start = time.monotonic()
    names, rows = [], []
    for cpu in loader(ds,ids,cfg,6,0,m['seed']):
        img = cpu['image'].cuda()
        names.extend(cpu['file_name'])
        with torch.autocast('cuda',dtype=torch.bfloat16):
            mirror = net(img.flip(-1),action_scale=1.,reason_scale=.6)['action_logits_final']
            v = net(img,action_scale=1.,reason_scale=.6)
            def reason(ap, pp):
                return net.reason_private(v['reason_nodes_primary'],v['patch_tokens_by_layer_raw'],v['evidence_token'],
                    v['evidence_map'],v['reason_action_bounded_contribution'],v['predicate_attention'],
                    v['predicate_probs'],v['reason_logits_primary'],reason_scale=.6,action_prior_enabled=ap,
                    predicate_prior_enabled=pp)['reason_logits_final']
            if not rows:
                torch.testing.assert_close(reason(True,True),v['reason_logits_final'],atol=0,rtol=0)
            row = dict(z=torch.cat([v['action_logits_final'],v['reason_logits_final']],1),
                       flip=remap_horizontal_flip_actions(mirror), gate=v['action_fusion_gate'],
                       primary=v['action_logits_primary'], visual=v['action_visual_logits_primary'],
                       reason_input=v['action_reason_logits_primary'], reason_base=v['reason_logits_primary'],
                       reason_visual=v['reason_logits_visual_primary'], no_action_prior=reason(False,True),
                       no_predicate_prior=reason(True,False), neither_prior=reason(False,False), y=truth(cpu))
            torch.testing.assert_close(row['gate']*row['visual']+(1-row['gate'])*row['reason_input'],
                                       row['primary'],atol=0,rtol=0)
        rows.append({k:w.float().cpu().numpy() for k,w in row.items()})
        del v, row
        if len(names)%300==0 or len(names)==len(ids):
            print('PATH',len(names),round(time.monotonic()-start,1),torch.cuda.max_memory_reserved()//2**20,flush=True)
    table = {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    if names!=[ds.samples[i].file_name for i in ids] or len(names)!=len(set(names)):
        raise ValueError('Training row mismatch')
    if not all(np.isfinite(v).all() for v in table.values()) or initial!=digest_state(task_state(net)):
        raise ValueError('Primary drift or invalid scores')
    src = np.array([prefix(k) for k in names])
    with threadpool_limits(limits=1):
        result = audit(table,src,dep,m['seed'])
    paths = [Path(__file__), *(Path(__file__).with_name('ci26_'+k+'.py') for k in ('risk_shift','transport'))]
    atomic(dest, dict(identity=m['identity'],base=sha,tag=tag,calibration=dep['hash'],names=names,
           seconds=time.monotonic()-start,inputs={p.name:file_sha256(p) for p in paths},results=result,
           counts=cells(table['y'].astype(bool),deploy(torch.as_tensor(table['z'],device='cuda'),
               torch.as_tensor(table['flip'],device='cuda'),dep).cpu().numpy(),dep['tau'].cpu().numpy())[0].tolist(),
           scope='Seen training RGB. Component replacement with other paths and mirror fixed. Donors are '
                 'different sources matched by pre-component score per label, not perfect counterfactuals. '
                 'Controls report flips relative to live; intervals are live minus control, conditional on '
                 'donor assignment. Not the complete reader or retrained ablations.'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for arg in ('root', 'dest'):
        parser.add_argument(arg, type=Path)
    parser.add_argument('tag')
    parser.add_argument('--small',action='store_true')
    run(**vars(parser.parse_args()))
