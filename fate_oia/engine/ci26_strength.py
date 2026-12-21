"""Train-only, source-held-out linear probes. No per-image representation is saved."""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import torch

from fate_oia.engine.ci26_base import atomic, file_sha256, loader, object_sha256, prefix, replay, truth
from fate_oia.engine.ci26_bench import setup
from fate_oia.engine.ci26_deploy import views
from fate_oia.engine.ci26_infer import restore
from fate_oia.models.ci26_policy import choose, start, margin


def moments(x, y):
    a = torch.cat((x, torch.ones_like(x[..., :1]), y[..., None].float()), -1).transpose(0, 1).double()
    return a.transpose(1, 2) @ a


def fit(a):
    n = a[:, -2, -2: -1]
    mean = a[:, -2] / n
    cov = a / n[..., None] - mean[:, :, None]*mean[:, None, :]
    h = cov[:, :-2, :-2]
    penalty = h.diagonal(dim1=1, dim2=2).sum(1)/n[:, 0] * 4 + 1.e-6
    mat = h + torch.eye(h.size(1), device=h.device)*penalty[:, None, None]
    weights = torch.linalg.solve(mat, cov[:, :-2, -1:]).squeeze(-1)
    return weights, mean[:, -1] - (mean[:, :-2]*weights).sum(-1)


def apply(x, model):
    w, bias = model
    return (x.double()*w).sum(-1) + bias


def matched(m, y, source):
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    if not len(pos) or not len(neg):
        return pos[:0], neg[:0]
    a, b = m[pos, None], m[neg][None]
    valid = ((a >= 0) == (b >= 0)) & (source[pos, None] != source[neg][None])
    dist = np.where(valid, abs(a-b), np.inf)
    j = dist.argmin(1)
    ok = dist.min(1) <= .1
    return pos[ok], neg[j[ok]]


def features(policy, s):
    st = start(s)
    menu = policy.menu(s, st, 0)
    reader = policy.reader
    idx = torch.arange(25, device=st['z'].device).expand(len(st['z']), -1)*4
    ins = choose(menu, idx)
    obs = policy.observe(s, st, 0, ins, ins['legal'])
    cross = choose(menu, idx+1)
    spatial = policy.observe(s, st, 0, cross, cross['legal'])
    out = dict(initial_logits=st['z'].clamp(-8,8)[:, None].expand(-1,25,-1), nodes=s['nodes'],
               layer16=obs['e'], spatial16=spatial['e'], coarse=ins['key'][:, :, 0]-ins['key'][:, :, 1])
    rows = torch.arange(len(idx), device=idx.device)[:, None, None, None, None]
    layers = torch.arange(3, device=idx.device)[None, None, None, :, None]
    for label, addresses in [('guided', ins['centers']), ('visual', choose(menu, idx+2)['centers'])]:
        sites = reader.center[addresses][..., None, None] + reader.offset
        x = s['detail'][rows, layers, sites].float()
        avg = x.mean(-2)
        diff = avg[:, :, 0]-avg[:, :, 1]
        out[label+'_layer384'] = diff[:, :, 2]-diff[:, :, 0]
        out[label+'_dc384'] = diff.mean(2)
        out[label+'_level384'] = avg.mean((2,3))
        out[label+'_contrast384'] = (x[:, :, 0, :, 0]-x[:, :, 1, :, 0]-diff).mean(2)
    return out, margin(s,st)


def compare(y, p, m, pred, groups):
    report = {}
    for task, labels in [('action', range(4)), ('reason', range(4,25))]:
        eligible = np.abs(m[:, labels]) <= 1.5
        rows = []
        for j in labels:
            a,b = matched(m[:, j], y[:, j], groups)
            both = (np.abs(m[a, j]) <= 1.5) & (np.abs(m[b, j]) <= 1.5)
            rows.append((j, a[both], b[both]))
        data = {}
        base = (y[:, labels]-p[:, labels])**2
        for k, values in pred.items():
            hits = [values[a,j]-values[b,j] for j,a,b in rows if len(a)]
            if not hits:
                raise ValueError('No comparable pairs')
            flat = np.concatenate(hits)
            after = (y[:, labels]-np.clip(p[:, labels]+values[:, labels], 0., 1.))**2
            data[k] = dict(pair_win=float(np.mean(flat>0)+.5*np.mean(flat==0)),
                           macro_win=float(np.mean([np.mean(v>0)+.5*np.mean(v==0) for v in hits])),
                           brier_reduction=float(np.mean((base-after)[eligible])))
        report[task] = dict(pairs=sum(len(a) for _,a,_ in rows), per_label=[len(a) for _,a,_ in rows],
                            near=int(eligible.sum()), probes=data)
    return report


@torch.inference_mode()
def run(source, dest):
    if dest.exists() or source.resolve() in dest.resolve().parents:
        raise ValueError('Write to a new path outside the reference')
    opt = replay.load_config('configs/vetra_ci26.yaml')
    cfg, ds, _, splits, _ = setup(opt)
    model, policy, dep = restore(source/'deployment.pth')
    ids = splits['base_only']
    val = {prefix(ds.samples[i].file_name) for i in ids if int(object_sha256(['probe9',prefix(ds.samples[i].file_name)])[:8],16)%3==0}
    held = [i for i in ids if prefix(ds.samples[i].file_name) in val]
    train = [i for i in ids if prefix(ds.samples[i].file_name) not in val]
    if len(set(train + held)) != len(ids) or set(train+held) != set(ids):
        raise RuntimeError('Overlap or omission')
    stats, rows = {}, []
    for fit_now, split in [(True, train), (False, held)]:
        seen = []
        for t,cpu in enumerate(loader(ds, split, cfg, 15, 6, opt['seeds'][0])):
            s = views(model, {'image':cpu['image'].cuda()}, dep, True)
            x,m = features(policy, s)
            y,p = truth(cpu).cuda(), s['p0']
            if fit_now:
                for k,v in x.items():
                    gram = moments(v, y-p)
                    if k not in stats:
                        stats[k] = gram
                    else:
                        stats[k].add_(gram)
            else:
                rows.append({k:v.cpu().numpy() for k,v in dict(y=y,p=p,m=m,**{
                    k:apply(v, params[k]) for k,v in x.items()}).items()})
            del s,x
            seen.extend(cpu['file_name'])
            if (t+1)%50==0:
                print('STRENGTH', 'fit' if fit_now else 'hold', len(seen), flush=True)
        if seen != [ds.samples[i].file_name for i in split]:
            raise RuntimeError('Unexpected sample order')
        if fit_now:
            params = {k:fit(v) for k,v in stats.items()}
            stats.clear()
    data = {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    report = compare(data.pop('y'), data.pop('p'), data.pop('m'), data, np.asarray([prefix(f) for f in seen]))
    report.update(fit=len(train), hold=len(held), hold_groups=len(val), frozen_base_seen_both=True,
                  split_sha=object_sha256([train, held]), checkpoint=file_sha256(source/'deployment.pth'))
    atomic(dest, report)
    print('STRENGTH_DONE',len(train),len(held),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('dest', type=Path)
    args = parser.parse_args()
    run(args.source,args.dest)
