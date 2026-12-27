"""Cross-query covariance inside the original 48/96 supports, not a new address selector."""
import argparse
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ci33_arbitrate_rgb import setup, probe, model, image, WEIGHT, digest_state, log, atomic
from ci33_ground_verify import load, digest, read, audit, check, OWNER, dec
from ci33_null import StreamingFit, apply, PLAN as NEWTON
from fate_oia.engine.ci27_replay import atomic_npz


ARMS = ('mean', 'variance', 'self', 'wrong', 'cross')
PLAN = dict(arms=list(ARMS), primary='cross', calibration=1312, outer=3124, batch=5,
            views=[.75, .25], rms=NEWTON['rms'], topk=[96, 48], test=False, cache=False,
            fit='single centered Newton residual, original scores fixed',
            gate=dict(act=.0005, exp=0., tp=5, control=True, silent_tp=0))
SIDE = [2, 3, *range(13, 25)]
FLIP = [1, 0, 5, 6, 7, 2, 3, 4, 11, 12, 13, 8, 9, 10]


def covariance(weights, vote, values):
    # Derivative of the weighted value mean w.r.t. an infinitesimal log-weight tilt.
    centered = vote - (vote*weights).sum(-1, keepdim=True)
    return (weights*centered) @ values


@torch.no_grad()
def features(p, rgb):
    raw = image.encode(p, rgb)
    field, local, aux, _, _ = model.predict(p.mod, p.net, raw, 'live')
    d, f = p.net['detail'], p.net['field']
    key, value = d.kv(raw.flatten(1, 2)).chunk(2, -1)
    key = F.layer_norm(key+d.pos(f.geo), (128,)); value = F.layer_norm(value, (128,))
    w = torch.cat((aux['aa'][:, 2:], aux['ar'][:, 9:]), 1)
    check((w[:, :2].gt(0).sum(-1)==96).all() and (w[:, 2:].gt(0).sum(-1)==48).all(), 'Budget')
    qr = F.layer_norm(d.rq(field['z'].tanh()).reshape(len(key), 21, 128), (128,))[:, 9:]
    qa = F.layer_norm(d.aq+d.cond(aux['c']), (128,))[:, 2:]
    owner = torch.as_tensor(OWNER[9:]-2, device=rgb.device, dtype=torch.long)
    polarity = w.new_tensor([1.]*6+[-1.]*6)
    membership = F.one_hot(owner, 2).T.float()
    strength = local['z'][:, 13:].sigmoid()*polarity
    qmix = F.normalize(membership @ (strength.unsqueeze(-1)*qr), dim=-1)*math.sqrt(128)
    cross = torch.cat((qmix, qa[:, owner]*polarity[None, :, None]), 1)
    align = lambda q: (q @ key.transpose(1, 2))/math.sqrt(128)
    cue = align(cross); avg = w @ value
    result = dict(mean=avg, variance=(w @ value.square()-avg.square()).clamp_min(0.),
                  self=covariance(w, align(torch.cat((qa, qr), 1)), value),
                  wrong=covariance(w, cue[:, FLIP], value), cross=covariance(w, cue, value))
    def restore(x):
        a, b = x.chunk(2)
        return .75*a.double()+.25*b[:, FLIP].double()
    return torch.stack(local['z'].chunk(2), 1).cpu().numpy(), {k: restore(v) for k, v in result.items()}


def run(data, root, smoke):
    torch.set_num_threads(3); torch.set_float32_matmul_precision('high')
    ds, _, cal, outer, labels, groups = probe.prepare(data)
    check(not set(groups[cal]) & set(groups[outer]), 'Source overlap')
    np.testing.assert_array_equal(np.asarray(SIDE)[FLIP], dec.PI[SIDE])
    ref = data/'ci33_ground01'; p = setup(data, data/'ci33_mid01'); p.net.requires_grad_(True)
    files = ['ci33_comoment.py', 'ci33_witness.py', 'ci33_query_probe.py', 'ci33_null.py',
             'ci33_arbitrate_rgb.py', 'ci33_image.py', 'ci33_ground_verify.py', 'ci33_mid_probe.py']
    m = dict(plan=PLAN, weight=WEIGHT, origin=audit.sha(ref/'COMPLETE.json'),
             encoder=digest_state(p.backbone.state_dict()), code={f:audit.sha(Path(__file__).with_name(f)) for f in files},
             split=read(data/'ci33_local_rgb.json')['split'])
    m['identity'] = digest(m); fit = StreamingFit(); params = None
    if not smoke:
        root.mkdir(exist_ok=False); atomic(root/'manifest.json', m); log(root, 'init', identity=m['identity'])
    for part, ids in [('cal', cal), ('outer', outer)]:
        base = load(data, ref, part); n = 0; deltas = []
        np.testing.assert_array_equal(base['names'], [ds.samples[i].file_name for i in ids])
        np.testing.assert_array_equal(base['y'], labels[ids])
        with np.load(ref/(part+'.npz'), allow_pickle=False) as z:
            views = z['views']; np.testing.assert_array_equal(z['names'], base['names'])
        for batch, ix in probe.batches(ds, ids, PLAN['batch'], 0):
            native, x = features(p, batch['image'].cuda()); sl = slice(n, n+len(ix)); n += len(ix)
            np.testing.assert_array_equal(native, views[sl])
            np.testing.assert_array_equal(ix, ids[sl])
            if part == 'cal':
                fit.add(x, torch.from_numpy(base['live'][sl][:, SIDE]).cuda(), torch.from_numpy(labels[ix][:, SIDE]).cuda())
            else:
                out = apply(x, params)
                deltas.append(torch.stack([out[k] for k in ARMS], 1).cpu().numpy())
            if smoke:
                test = apply(x, fit.solve()); check(all(t.isfinite().all() for t in test.values()), 'Solve failure')
                print('COMOMENT_OK', native.shape, x['cross'].shape, flush=True); return
            if n in (5, len(ids)) or n%250==0: log(root, part, n=n, peak_mb=torch.cuda.max_memory_reserved()//2**20)
        check(n==len(ids) and digest_state(p.net.state_dict())==WEIGHT and
              digest_state(p.backbone.state_dict())==m['encoder'], 'Frozen state drift')
        if part=='cal':
            check(fit.n==1312, 'Training coverage'); params = fit.solve()
            par_hash = atomic_npz(root/'coef.npz', **{k:torch.stack(v).cpu().numpy() for k,v in params.items()})
        else:
            dx = np.concatenate(deltas); check(np.isfinite(dx).all(), 'Nonfinite correction')
            raw_hash = atomic_npz(root/'pred.npz', names=base['names'], delta=dx)
    atomic(root/'COMPLETE.json',dict(identity=m['identity'], coeff=par_hash, pred=raw_hash, exact=True, n=n))
    log(root,'complete',identity=m['identity'],sha=raw_hash)


if __name__=='__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--root', type=Path, required=True); parser.add_argument('--smoke',action='store_true')
    run(**vars(parser.parse_args()))
