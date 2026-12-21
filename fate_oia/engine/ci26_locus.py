"""Train-side location audit. Compare equally addressed readouts before fitting a router."""
import argparse
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from torch.nn import functional as F

from fate_oia.engine.ci26_anchor import fit_offsets, source_folds
from fate_oia.engine.ci26_audit import matched_centers
from fate_oia.engine.ci26_base import atomic, file_sha256, object_sha256, prefix, replay
from fate_oia.engine.ci26_bench import setup
from fate_oia.engine.ci26_deploy import metrics, NAMES
from fate_oia.engine.ci26_infer import restore
from fate_oia.engine.ci26_node_fit import learn, normalize
from fate_oia.engine.ci26_node_replay import stream
from fate_oia.engine.ci26_polar_probe import statistics, fit
from fate_oia.engine.ci26_reach import ceiling, confusion
from fate_oia.models.ci26_policy import choose, margin, start


@contextmanager
def keys_before_mixing(backbone, layers):
    # The same RGB forward produces these keys. Only retain the last view in the batch.
    slots, handles = {}, []
    def tap(layer):
        def capture(module, args, out):
            if out.ndim != 3 or out.size(1) != 3601 or out.size(2) != 3*384:
                raise ValueError('Unexpected DINO QKV layout')
            slots[layer] = out[:, 1:, 384:768].detach().contiguous()
        return capture
    try:
        for k in layers:
            handles.append(backbone.blocks[k-1].attn.qkv.register_forward_hook(tap(k)))
        yield slots
    finally:
        for h in handles:
            h.remove()
        slots.clear()


def locations(reader, menu):
    cells = menu['centers']
    x = cells.reshape(-1, 2)
    other, ok = matched_centers(x, x)
    if not ok.all():
        raise ValueError('No same-row, same-sector match')
    other = other.reshape_as(cells)
    offsets = menu['sites']-reader.center[cells]
    probes = torch.stack((menu['sites'], reader.center[other]+offsets), 1)
    pts = probes[..., None]+reader.offset
    blocks = (pts//80//5)*16+pts%80//5
    if not (blocks == torch.stack((cells, other), 1)[..., None]).all():
        raise ValueError('Moved support left its block')
    return pts


def local(field, points):
    rows = torch.arange(len(points), device=points.device).view(-1, 1, 1, 1, 1)
    values = torch.stack([z[rows, points].float().mean(-2) for z in field], -2)
    return F.layer_norm(values, (values.size(-1),))


def views_at(policy, s, slots, layers):
    st = start(s)
    m = margin(s, st)
    idx = 4*torch.arange(25, device=m.device).expand(len(m), -1)
    ins = choose(policy.menu(s, st, 0), idx)
    if not ins['legal'].all() or not (ins['op'] == 0).all():
        raise ValueError('Not a guided first-layer request')
    pos = locations(policy.reader, ins)
    x = local(s['raw'].unbind(1), pos)
    k = local([slots[i] for i in layers], pos)
    # Train on the live addresses. The identical direction and scaling apply to the sham.
    features = dict(raw=x.flatten(3), key=k.flatten(3), layer_gap=(x[..., 2, :]-x[..., 0, :]).flatten(3),
                    avg=x.mean(-2).flatten(3), key_early=k[..., 0, :].flatten(3), key_late=k[..., -1, :].flatten(3),
                    two_pole_gap=(x[:, :, :, 0]-x[:, :, :, 1]).flatten(3))
    reader = policy.reader
    shifts = pos[:, 1, :, :, 0]
    # The center index of each cross is first in reader.offset.
    if reader.offset[0] != 0:
        raise ValueError('Unexpected sampling convention')
    wrong = reader.purchase(s, ins['centers'], ins['op'], ins['legal'], sites=shifts)
    actual, ctrl = [policy.observe(s, st, 0, ins, ins['legal'], mode='compressed', values=v)
                    for v in (None, wrong)]
    features['compressed'] = torch.stack((actual['e'][..., :160], ctrl['e'][..., :160]), 1)
    features['node'] = s['nodes'][:, None].expand(-1, 2, -1, -1)
    context = torch.cat((m.clamp(-5, 5)[:, None].expand(-1, 25, -1),
                         s['original'][:, :, None].clamp(-8, 8)), -1)
    return m, context, features


def paired_strength(y, m, fold, a, b, delta):
    if (m.shape != y.shape or m.shape[1] != 25 or delta.shape != (len(y), 2, 25) or
            not np.isfinite(delta).all() or not np.isin(y, [0, 1]).all() or
            fold.shape != (len(y),) or not np.isfinite(m).all()):
        raise ValueError('Invalid held-out readout')
    z = a+b*m.clip(-10, 10)
    u = z[:, None]+b*delta
    loss = np.logaddexp(0., u)-y[:, None]*u
    gain = np.logaddexp(0., z)-y*z-loss[:, 0]
    vs_sham = loss[:, 1]-loss[:, 0]
    pred = m[:, None]+delta >= 0
    base, y = m >= 0, y.astype(bool)
    c = confusion(metrics(y, base))
    out = {}
    for name, sl in [('action', slice(4)), ('reason', slice(4, 25))]:
        keep = abs(m[:, sl]) <= 1.5
        actual = pred[:, 0, sl]
        changed = actual != base[:, sl]
        fixed, hurt = changed & (actual == y[:, sl]), changed & (actual != y[:, sl])
        def mean(x, mask):
            return float(x[:, sl][mask].mean()) if mask.any() else None
        out[name] = dict(near=int(keep.sum()), gain=mean(gain, keep), advantage=mean(vs_sham, keep),
            advantage_folds=[mean(vs_sham, keep & (fold[:, None] == k)) for k in range(5)],
            corrected=int(fixed.sum()), harmed=int(hurt.sum()),
            additions=[int((v & actual).sum()) for v in (fixed, hurt)],
            optimistic=ceiling(c[:, sl], (fixed & actual).sum(0), (fixed & ~actual).sum(0)))
    out['all_queries'] = metrics(y, pred[:, 0])
    out['all_queries_sham'] = metrics(y, pred[:, 1])
    return out


def assignments(ds, names):
    by_name = {s.file_name:i for i, s in enumerate(ds.samples)}
    rows, owners = {}, {}
    for role in ('proposal', 'approval', 'route', 'C'):
        rows[role] = [by_name[n] for n in names[role]]
        for n in names[role]:
            if owners.setdefault(prefix(n), role) != role:
                raise ValueError('Cross-role source overlap')
    if sorted(sum(rows.values(), [])) != list(range(len(ds))) or len(ds) != 16082:
        raise ValueError('Need all unique training rows')
    return rows


@torch.no_grad()
def run(root, dest, smoke=False):
    if dest.exists() or root.resolve() in dest.resolve().parents:
        raise ValueError('Need a new audit directory')
    digest = file_sha256(root/'deployment.pth')
    if digest != '489b17ab39a909e9e4ef7c41ebfa42127e77ca5c3d94fa753f1ae7d3dfae356d':
        raise ValueError('Requires the frozen 9b deployment')
    cfg, ds, _, _, _ = setup(replay.load_config('configs/vetra_ci26.yaml'))
    names = json.loads((root/'reader_split.json').read_bytes())['names']
    ids = assignments(ds, names)
    model, policy, dep = restore(root/'deployment.pth')
    dino = model.foundation.dino
    layers = dino.selected_layers
    if tuple(layers) != (3, 7, 11):
        raise ValueError('Wrong backbone stages')
    ident = dict(model=digest, smoke=smoke, roles={k:[len(v), object_sha256(names[k])] for k, v in ids.items()})
    atomic(dest/'manifest.json', ident)
    stats, heads, support = {}, {}, {}
    with keys_before_mixing(dino.backbone, layers) as slots:
        for role in ('proposal', 'approval', 'route'):
            selected = ids[role][:90] if smoke else ids[role]
            seen, rows = [], []
            for s, y, files in stream(ds, selected, cfg, 20260806, model, dep, role):
                m, c, x = views_at(policy, s, slots, layers)
                slots.clear()
                seen.extend(files)
                if role == 'proposal':
                    part = statistics(c, y.to(m.device), {k:v[:, 0] for k,v in x.items()}, .2+torch.exp(-m.abs()))
                    for k,v in part.items():
                        if k not in stats:
                            stats[k] = v
                        else:
                            stats[k].add_(v)
                else:
                    scores = {k:(v*directions[k]).sum(-1) for k,v in x.items()}
                    rows.append({k:v.cpu().numpy() for k,v in dict(y=y, m=m, c=c, **scores).items()})
                del s, x
            if seen != names[role][:len(selected)]:
                raise ValueError('Unexpected source sequence')
            print('LOCUS', role, len(seen), torch.cuda.max_memory_reserved()//2**20, flush=True)
            if role == 'proposal':
                directions = fit(stats)
                stats.clear()
                continue
            data = {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
            m, y, c = [data[k] for k in ('m', 'y', 'c')]
            fold = source_folds(seen)
            if role == 'approval':
                a, b = fit_offsets(m, y)
                for k in directions:
                    heads[k], support[k] = learn(c, data[k][:, 0], m, y, fold)
                atomic(dest/'fit.json', support)
                atomic(dest/'weights.pth', dict(model=digest, directions={k:v.cpu() for k,v in directions.items()},
                       heads={k:{j:torch.as_tensor(x) for j,x in h.items()} for k,h in heads.items()}))
                continue
            c = np.concatenate((np.ones_like(c[..., :1]), c), -1).astype(float)
            report = {}
            for k,w in heads.items():
                value = normalize(c[:, None], data[k], w['context'], w['rms'])
                delta = np.clip(value*w['scale'], -1.5, 1.5)*w['gate']
                report[k] = paired_strength(y, m, fold, a, b, delta)
                if k == 'node' and not np.array_equal(delta[:, 0], delta[:, 1]):
                    raise ValueError('Nonspatial control depends on site')
                print('RESULT', k, [(task, report[k][task]['corrected'], report[k][task]['harmed'],
                      report[k][task]['advantage']) for task in ('action', 'reason')], flush=True)
            atomic(dest/'result.json', dict(**ident, n=len(seen), base=metrics(y, m>=0), arms=report,
                scope='Teacher-free frozen 9b. The primary saw all train images. Fit directions only on proposal, '
                      'scales only on approval; route labels are used only for this readout screen. No test rows. '
                      'All 25 queries are evaluated, not a deployable two-read policy. Keys are pre-mixing within '
                      'the tapped block, not free of context from earlier blocks. No spatial claim for node.'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('dest', type=Path)
    parser.add_argument('--smoke', action='store_true')
    with threadpool_limits(limits=1):
        run(**vars(parser.parse_args()))
