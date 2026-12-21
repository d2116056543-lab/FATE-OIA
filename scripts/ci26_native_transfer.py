"""Can the frozen task decoder use detail discarded by the window pooling head?"""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from ci26_csr import choose_window, gather_maps, rectangles
from ci26_dmrf_trial import sample
from ci26_native_read import decode, local_field, same_support
from ci26_transport import snapshot
from fate_oia.engine.ci26_base import atomic, digest_state, file_sha256, prefix, task_state
from fate_oia.engine.ci26_deploy import deploy, metrics, NAMES, views
from fate_oia.engine.ci26_eval import paired
from fate_oia.models.ci26_policy import margin, start


def project(field, index):
    # Area integration over 2x2 native tokens. A window ends halfway through
    # the centre row of the global grid, so that row gets half a contribution.
    n, l, cells, dim = field.shape
    if cells != 3600 or len(index) != n or index.ndim != 1:
        raise ValueError('Incorrect native geometry')
    boxes = rectangles(index)[:, 0]
    native = torch.arange(cells, device=field.device)
    x = (native % 80 + boxes[:, 0, None]//8)//2
    y = (native // 80 + boxes[:, 1, None]//8)//2
    address = 80*y + x
    out = torch.zeros_like(field)
    out.scatter_add_(2, address[:, None, :, None].expand(n, l, cells, dim), field*.25)
    return out


def check_geometry():
    idx = torch.arange(6)
    values = torch.ones(6, 1, 3600, 1)
    image = project(values, idx).reshape(6, 45, 80)
    for i in range(6):
        expected = torch.zeros(45, 80)
        start_x = (i%3)*20
        expected[slice(0, 22) if i<3 else slice(23, 45), start_x:start_x+40] = 1.
        expected[22, start_x:start_x+40] = .5
        torch.testing.assert_close(image[i], expected, rtol=0, atol=0)
    assert not project(values-values, idx).count_nonzero()


def summarize(table, names, seed):
    y = table.pop('y').astype(bool)
    tau = table.pop('tau')
    index = table.pop('index')
    called = {k:v >= tau for k,v in table.items()}
    if not np.array_equal(table['zero'], table['replay']):
        raise ValueError('Decoder replay changed original probabilities')
    old = called['zero']
    out = {}
    def losses(p):
        return -np.log(np.where(y, p, 1-p).clip(1.e-12))
    for key, b in called.items():
        v = metrics(y, b)
        gain = losses(table['zero'])-losses(table[key])
        for task, sl in (('act', slice(4)), ('exp', slice(4, None))):
            good, bad = (b!=old)&(b==y), (b!=old)&(b!=y)
            v[task] = np.stack([(good&y)[:, sl], (bad&~y)[:, sl], (good&~y)[:, sl], (bad&y)[:, sl]]).sum((1,2)).tolist()
            v[task+'_by_class'] = np.stack([(good&y)[:, sl], (bad&~y)[:, sl], (good&~y)[:, sl], (bad&y)[:, sl]]).sum(1).T.tolist()
            for suffix, mask in (('all', np.ones_like(y)), ('miss', y&~old), ('false_alarm', ~y&old),
                                 ('correct', old==y)):
                g = gain[:, sl][mask[:, sl]]
                v[task+'_'+suffix] = [len(g), float(g.mean()) if len(g) else None]
        out[key] = v
        print(key, *(round(v[k], 6) for k in NAMES), v['act'], v['exp'], flush=True)
    groups = [prefix(k) for k in names]
    controls = {k:b for k,b in called.items() if k not in ('replay','detail')}
    bootstrap = paired(y, dict(live=called['detail'], **controls), groups, 2000, seed)
    return dict(scores=out, intervals=bootstrap, windows=np.bincount(index, minlength=6).tolist())


@torch.no_grad()
def run(root, dest, tag, small=False):
    check_geometry()
    if dest.exists() or root.resolve() in dest.resolve().parents:
        raise ValueError('Select a new side file')
    meta, sha, _, ds, splits, net, dep = snapshot(root, tag)
    initial = digest_state(task_state(net))
    seed = meta['seed']
    ids, names = sample(ds, splits, meta, 3000, 1500, 3000, 1002)
    count = 36 if small else 1500
    names = names['route'][:count]
    rows = []
    clock = time.monotonic()
    for a in range(0, count, 6):
        part = ids['route'][a:a+6]
        files = names[a:a+6]
        if files != [ds.samples[i].file_name for i in part]:
            raise ValueError('Changed rows')
        low, images = decode(ds, part)
        s = views(net, dict(image=low.cuda()), dep, True)
        m = margin(s, start(s))
        index, _ = choose_window(gather_maps(s, net.foundation.trunk.acquisition.reader), m)
        src = np.array([prefix(f) for f in files])
        blocked = torch.as_tensor(src[:, None]==src[None, :], device=m.device)
        if blocked.all(1).any():
            raise RuntimeError('No donor from another source')
        dist = torch.cdist(m[:, :4].clamp(-5,5), m[:, :4].clamp(-5,5))
        donor = dist.masked_fill(blocked, torch.inf).argmin(1)
        def encode(x):
            return local_field(net.foundation.dino, x, 6)
        def read(x, im, site):
            h, l = same_support(x, im, rectangles(site))
            return encode(h), encode(l)
        raw = s['raw'].float()
        def evaluate(field):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = net.decode_from_field(dict(patch_tokens_by_layer=field.to(s['raw'])),
                                            action_scale=1., reason_scale=.6)
            z = torch.cat((out['action_logits_final'], out['reason_logits_final']), 1).float()
            return deploy(z, s['flip'], dep)
        h, l = read(low, images, index)
        delta = project(h-l, index)
        support = project(torch.ones_like(h[:, :1, :, :1]), index)
        row = dict(index=index, tau=s['tau'].expand_as(s['p0']), zero=s['p0'], replay=evaluate(raw),
                   detail=evaluate(raw+delta), reversed=evaluate(raw-delta),
                   high=evaluate(raw*(1-support)+project(h, index)),
                   low=evaluate(raw*(1-support)+project(l, index)))
        if not torch.equal(row['zero'], row['replay']):
            raise ValueError('Changed result at zero intervention')
        # The scene, recipient support and mirror view stay fixed in both controls.
        h, l = read(low, images, (index+3)%6)
        row['displaced'] = evaluate(raw+project(h-l, index))
        h, l = read(low[donor.cpu()], [images[i] for i in donor.tolist()], index)
        row['donor'] = evaluate(raw+project(h-l, index))
        row['y'] = torch.tensor([list(ds.samples[i].action)+list(ds.samples[i].reason) for i in part])
        rows.append({k:v.cpu().numpy() for k,v in row.items()})
        if a+6 == count or (a+6)%150 == 0:
            print('TRANSFER', a+6, round(time.monotonic()-clock, 1), torch.cuda.max_memory_reserved()//2**20, flush=True)
    table = {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    if not all(np.isfinite(v).all() for v in table.values()) or digest_state(task_state(net)) != initial:
        raise RuntimeError('Nonfinite values or changed primary')
    with threadpool_limits(limits=1):
        result = summarize(table, names, seed)
    paths = [Path(__file__), *(Path(__file__).with_name('ci26_'+f+'.py') for f in
             ('csr', 'dmrf_trial', 'native_read', 'factor_strength', 'transport'))]
    atomic(dest, dict(identity=meta['identity'], base=sha, calibration=dep['hash'], tag=tag, names=names,
           seed=seed, results=result, inputs={p.name:file_sha256(p) for p in paths},
           seconds=time.monotonic()-clock, peak_mib=torch.cuda.max_memory_reserved()//2**20,
           scope='Training-side frozen decoder challenge. No fit. Same image, fixed mirror. All 25 labels '
                 'can change; not a sparse-authorization score. Two extra encodings for detail excluding controls. '
                 'Native-minus-low is an intervention in feature space, not an on-manifold guarantee.'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for arg in ('root', 'dest'):
        parser.add_argument(arg, type=Path)
    parser.add_argument('tag')
    parser.add_argument('--small', action='store_true')
    run(**vars(parser.parse_args()))
