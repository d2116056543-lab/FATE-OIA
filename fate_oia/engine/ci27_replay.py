"""Same-image, equal-budget controls for conditional evidence on a frozen primary."""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import torch

from fate_oia.engine.ci26_base import file_sha256, log, move, prefix, truth, remap_horizontal_flip_actions
from fate_oia.engine.ci26_deploy import deploy, metrics
from fate_oia.engine.ci27_objective import values


@torch.no_grad()
def raw_inputs(primary, images, dep):
    primary.eval()
    with torch.autocast('cuda', dtype=torch.bfloat16):
        flip = primary(images.flip(-1), action_scale=1., reason_scale=.6)
        zflip = remap_horizontal_flip_actions(flip['action_logits_final']).float()
        del flip
        out = primary(images, action_scale=1., reason_scale=.6)
        z = torch.cat((out['action_logits_final'],out['reason_logits_final']),1).float()
    p = deploy(z, zflip, dep)
    return (out['patch_tokens_by_layer_raw'],p,dep['tau'],out['label_attention'],
            out['predicate_attention'],out['predicate_probs'])


def donor_for(names, device):
    g = [prefix(n) for n in names]
    for offset in range(1, len(g)):
        if all(a != b for a, b in zip(g, g[offset:]+g[:offset])):
            return torch.arange(len(g),device=device).roll(-offset)
    raise RuntimeError('Need a non-self cross-source donor for every row')


def atomic_npz(path, **fields):
    tmp = path.with_suffix('.npz.part')
    with tmp.open('wb') as fp:
        np.savez_compressed(fp, **fields)
    os.replace(tmp, path)
    return file_sha256(path)


def errors(y, before, after):
    fix, harm = (before != y) & (after == y), (before == y) & (after != y)
    return {k:v.sum(0).tolist() for k,v in dict(recover=fix & y, remove=fix & ~y,
                                                introduced_fp=harm & ~y, deleted_tp=harm & y).items()}


@torch.no_grad()
def compare(reader, features, ref, donors, extended=True):
    s = reader.propose(*features)
    zero = reader.route(s,ref,0)
    if not torch.equal(zero['decision'],s['b']):
        raise AssertionError('Free edit at budget zero')
    free = reader.route(s,ref)
    forced = reader.route(s,ref,2)
    out = dict(initial=s['b'], p0=s['p'], margin=s['margin'], q0=s['z0'].sigmoid(),
               candidates=s['poles'], roles=s['identity'], free=free['decision'],
               spent=free['count'], free_q=free['q'], free_first=free['first'], free_second=free['second'],
               first_value=free['first_value'], second_value=free['second_value'],
               first=forced['first'], second=forced['second'], a=forced['a'], b=forced['b'],
               label_a=forced['label_a'], label_b=forced['label_b'], four=forced['z'],
               live=forced['decision'], live_q=forced['q'])
    controls = {'state':dict(mode='state',fixed=forced), 'wrong':dict(mode='wrong_content',fixed=forced),
                'donor':dict(mode='donor',fixed=forced,donor=donors),
                'pre':dict(mode='pre'), 'wrong_feedback':dict(mode='wrong_feedback',donor=donors),
                'common':dict(content='common',fixed=forced), 'contrast':dict(content='contrast',fixed=forced),
                'only_a':dict(fixed=forced), 'random':dict(mode='random'), 'saliency':dict(mode='saliency')}
    if extended:
        for kind in ('contrast','both'):
            for mode in ('pre','live'):
                for shared in (False,True):
                    tag = '%s_%s_%s' % (kind,mode,'shared' if shared else 'split')
                    controls[tag] = dict(content=kind,mode=mode,shared=shared)
    for key,kw in controls.items():
        budget = 1 if key=='only_a' else 2
        r = reader.route(s,ref,budget,**kw)
        if not (r['count']==budget).all():
            raise AssertionError('Cost mismatch')
        if 'fixed' in kw and budget==2:
            if not torch.equal(forced['first'],r['first']) or not torch.equal(forced['second'],r['second']):
                raise AssertionError('Unmatched addresses')
        out[key] = r['decision']
        out[key+'_q'] = r['q']
        if key in ('pre','wrong_feedback'):
            out[key+'_b'] = r['b']
    for key,kwargs in [('free_pre',dict(mode='pre')), ('free_state',dict(mode='state',fixed=free)),
                       ('free_wrong',dict(mode='wrong_content',fixed=free)),
                       ('free_wrong_feedback',dict(mode='wrong_feedback',donor=donors))]:
        r = reader.route(s,ref,free['count'],**kwargs)
        if not torch.equal(r['count'],free['count']):
            raise AssertionError('Unmatched free budget')
        out[key] = r['decision']
        out[key+'_q'] = r['q']
    if extended:
        for mode in ('attention','named','shuffle'):
            alt = reader.propose(*features,mode=mode)
            r = reader.route(alt,ref,2)
            out[mode],out[mode+'_q'] = r['decision'],r['q']
        for key, kwargs in [('replace_reroute',dict(mode='wrong_content')),
                            ('donor_reroute',dict(mode='donor',donor=donors))]:
            r = reader.route(s,ref,2,**kwargs)
            out[key],out[key+'_q'] = r['decision'],r['q']
    return out


def summary(rows):
    y = rows['y'].astype(bool)
    initial = rows['initial']
    err = initial != y
    report = {}
    for key, arr in rows.items():
        if arr.dtype != np.bool_ or arr.shape != y.shape or key=='y':
            continue
        item = metrics(y, arr)
        item.update(errors(y,initial,arr))
        q = rows.get(key+'_q')
        if q is not None:
            nll = -np.log(np.clip(np.where(err,q,1.-q).astype('float64'),1e-9,1.))
            item.update(act_nll=float(nll[:,:4].mean()),exp_nll=float(nll[:,4:].mean()))
        report[key] = item
    return report


@torch.no_grad()
def evaluate(root, tag, primary, reader, dep, ld, expectation, extended=True):
    reader.eval()
    rows, names, source_donors = {}, [], []
    timing = []
    for batch in ld:
        batch_names = batch['file_name']
        if expectation[len(names):len(names)+len(batch_names)] != batch_names:
            raise RuntimeError('Evaluation order changed')
        donors = donor_for(batch_names, dep['tau'].device)
        names.extend(batch_names)
        source_donors.extend(batch_names[i] for i in donors.tolist())
        # Forward receives images only. Score and compute interactions after every route is fixed.
        images = batch['image'].cuda(non_blocking=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        inputs = raw_inputs(primary, images, dep)
        s = reader.propose(*inputs)
        single = reader.route(s,dep['ref'])
        torch.cuda.synchronize()
        timing.append((time.perf_counter()-t0)*1000/len(images))
        row = compare(reader,inputs,dep['ref'],donors,extended)
        if not torch.equal(single['decision'],row['free']) or not torch.equal(single['count'],row['spent']):
            raise AssertionError('Single policy and intervention replay disagree')
        row['y'] = truth(batch).to(images.device).bool()
        err = (row['initial']!=row['y']).float()
        score,gain = values(row['four'],err,row['initial'],dep['ref'])
        row['four_utility'], row['four_loggain'] = score, gain
        for k,v in row.items():
            if v.is_floating_point() and not torch.isfinite(v).all():
                raise FloatingPointError(k)
            rows.setdefault(k,[]).append(v.cpu().numpy())
        del s, single, row, inputs
    if names!=expectation or len(names)!=len(set(names)):
        raise RuntimeError('Evaluation membership mismatch')
    rows = {k:np.concatenate(v) for k,v in rows.items()}
    rows.update(names=np.array(names), donor_names=np.array(source_donors), tau=dep['tau'].cpu().numpy())
    if not np.array_equal(rows['initial'], rows['p0']>=rows['tau']):
        raise AssertionError('Cannot reconstruct initial decision')
    sha = atomic_npz(root/(tag+'.npz'), **rows)
    result = summary(rows)
    counts = np.bincount(rows['spent'],minlength=3).tolist()
    log(root,'readout',tag=tag,n=len(names),hash=sha,reads=counts,feedback_changes=int((rows['b']!=rows['pre_b']).sum()),
        batch_ms_per_image_median=float(np.median(timing)),batch_ms_per_image_p95=float(np.percentile(timing,95)),
        scores={k:[round(result[k][v],6) for v in ('Act_mF1','Act_oF1','Exp_mF1','Exp_oF1')]
                for k in ('initial','free','state','live','pre','wrong','contrast','common')})
    return dict(scores=result,n=len(names),hash=sha,reads=counts,tag=tag)
