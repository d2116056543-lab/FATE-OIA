"""Do omitted depths contain conditional information at existing predicate addresses?"""
import argparse
from pathlib import Path

import numpy as np
import torch
from ci33_arbitrate_rgb import setup, probe, model, image, WEIGHT, digest_state, log, atomic
from ci33_ground_verify import OWNER, digest, read, audit, check, dec
from ci33_lift_verify import archive
from fate_oia.engine.ci27_replay import atomic_npz
from fate_oia.utils.aie_hashes import file_sha256


ARMS = ('transfer', 'wrong', 'shift', 'self', 'old', 'direct', 'cls', 'scene')
PLAN = dict(cal=1312, outer=3124, batch=5, cache=False, development=False,
            depths=[3, 5, 7, 10, 12], ridge_trace=.1, width=384, arms=ARMS,
            primary='transfer', mirror=.25, first_order=4.,
            admission='Both macros improve and equal-volume TP >=5/2 vs original; '
                      '>=3 action TP vs wrong, shift, self, old with one-sided prefix p<.05 each. '
                      'Other arms exploratory only; no development tuning.')


def addresses(aa, ar):
    owner = torch.as_tensor(OWNER, device=aa.device, dtype=torch.long)
    groups = torch.nn.functional.one_hot(owner, 4).T.to(aa)
    groups = groups / groups.sum(1, keepdim=True)
    cross = torch.cat((groups @ ar, aa[:, owner]), 1)
    other = torch.tensor([1, 0, 3, 2], device=aa.device)
    wrong = torch.cat((cross[:, other], aa[:, other[owner]]), 1)
    shift = cross.reshape(len(aa), 25, 9, 16, 25).roll(8, 3).flatten(2)
    return cross, wrong, shift, torch.cat((aa, ar), 1)


@torch.no_grad()
def extract(p, rgb):
    # Observe the same two frozen forwards. Hooks neither return a value nor edit the input.
    history = {5: [], 10: []}
    def record(level):
        def save(module, args, value):
            history[level].append(p.backbone.norm(value))
        return save
    hooks = [p.backbone.blocks[d-1].register_forward_hook(record(d)) for d in history]
    try:
        raw = image.encode(p, rgb)
    finally:
        for hook in hooks:
            hook.remove()
    _, local, aux, _, _ = model.predict(p.mod, p.net, raw, 'live')
    aa, ar = aux['aa'], aux['ar']
    check((aa.gt(0).sum(-1) == 96).all() and (ar.gt(0).sum(-1) == 48).all(), 'Address drift')
    cross, wrong, shift, own = addresses(aa, ar)
    check(all(len(h) == 2 for h in history.values()), 'Unexpected backbone count')
    hidden = (torch.cat(history[5]).float() + torch.cat(history[10]).float()) / 2
    check(hidden.shape == (len(raw), 3605, 384), 'Patch layout')
    mid = hidden[:, 5:].reshape(len(raw), 9, 5, 16, 5, 384).transpose(2, 3).reshape(len(raw), 3600, 384)
    x3, x7, x12 = raw.flatten(1, 2).chunk(3, -1)
    # Equal-weight average of linear interpolants to depth 5 and depth 10.
    old = .25*x3 + .45*x7 + .30*x12
    delta = mid - old
    pooled = torch.cat((cross, wrong, shift, own), 1) @ delta
    new = dict(zip(ARMS[:4], pooled.chunk(4, 1)))
    new.update(old=cross @ old, direct=cross @ mid,
               cls=hidden[:, :1].expand(-1, 25, -1), scene=delta.mean(1, keepdim=True).expand(-1, 25, -1))
    return torch.stack(local['z'].chunk(2), 1).cpu().numpy(), new


class CenteredProbe:
    """Per-label least squares from streamed sufficient statistics. No sample features on disk."""
    def __init__(self):
        self.n = 0
        self.sums = {}
        self.weights = {}

    def add(self, features, target):
        self.n += len(target)
        for k, x in features.items():
            v = torch.cat((x.double(), target.double().unsqueeze(-1)), -1).transpose(0, 1)
            v = torch.nn.functional.pad(v, (1, 0), value=1.)
            if k not in self.sums:
                self.sums[k] = v.transpose(1, 2) @ v
            else:
                self.sums[k].baddbmm_(v.transpose(1, 2), v)

    def fit(self):
        check(not self.weights and self.n > 1, 'Fit once')
        for k, gram in self.sums.items():
            check((gram[:, 0, 0] == self.n).all(), 'Support drift')
            mean = gram[:, 0, 1:] / self.n
            cov = gram[:, 1:, 1:] - self.n * mean.unsqueeze(2) * mean.unsqueeze(1)
            xx = cov[:, :-1, :-1]
            trace = xx.diagonal(dim1=-2, dim2=-1).sum(1)
            check((trace > 0).all(), 'No variation')
            xx.diagonal(dim1=-2, dim2=-1).add_(PLAN['ridge_trace'] * trace[:, None])
            w = torch.linalg.solve(xx, cov[:, :-1, -1:]).squeeze(-1)
            check(torch.isfinite(w).all(), 'Invalid probe')
            self.weights[k] = (mean[:, :-1].clone(), w)
        self.sums.clear()

    def apply(self, features):
        out = {}
        for k, (mean, w) in self.weights.items():
            z = ((features[k].double() - mean) * w).sum(-1)
            out[k] = torch.stack(z.chunk(2), 1).cpu().numpy()
        return out


def run(data, root, smoke):
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision('high')
    ds, _, cal, outer, y, groups = probe.prepare(data)
    ref = data / 'ci33_lift01'
    check(not set(groups[cal]) & set(groups[outer]), 'Source overlap')
    p = setup(data, data / 'ci33_mid01')
    p.net.requires_grad_(True)
    backbone = digest_state(p.backbone.state_dict())
    code = ['ci33_depth_rgb.py', 'ci33_witness.py', 'ci33_arbitrate_rgb.py', 'ci33_query_probe.py',
            'ci33_image.py', 'ci33_lift_verify.py', 'ci28_regfull.py', 'ci28_fcrd.py', 'ci33_trial.py']
    m = dict(plan=PLAN, parent=audit.sha(ref/'COMPLETE.json'), weight=WEIGHT, backbone=backbone,
             code={k: audit.sha(Path(__file__).with_name(k)) for k in code})
    m['identity'] = digest(m)
    stream = CenteredProbe()
    hashes = read(data/'ci27_scan01/data.json')['hashes']
    if not smoke:
        root.mkdir(exist_ok=False)
        atomic(root/'manifest.json', m)
        log(root, 'init', identity=m['identity'])
    results = {}
    for part, ids in [('cal', cal), ('outer', outer)]:
        old = archive(data, ref, part)
        names = [ds.samples[i].file_name for i in ids]
        np.testing.assert_array_equal(names, old['names'])
        np.testing.assert_array_equal(y[ids], old['y'])
        rows = {}
        pos = 0
        for batch, ix in probe.batches(ds, ids, PLAN['batch'], 0):
            check(all(file_sha256(ds.samples[i].image_path) == hashes[i] for i in ix), 'RGB drift')
            live, features = extract(p, batch['image'].cuda())
            sl = slice(pos, pos + len(ix))
            pos += len(ix)
            np.testing.assert_array_equal(live, old['views']['live'][sl])
            obs = dict(live=live)
            if part == 'cal':
                residual = old['y'][sl].astype(float) - dec.sigmoid(old['live'][sl])
                target = torch.as_tensor(np.concatenate((residual, residual[:, dec.PI])), device='cuda')
                stream.add(features, target)
            else:
                obs.update(stream.apply(features))
            if smoke:
                stream.fit()
                out = stream.apply(features)
                check(tuple(out) == ARMS and all(v.shape == (5, 2, 25) for v in out.values()), 'Shapes')
                print('DEPTH_OK', m['identity'], torch.cuda.max_memory_reserved()//2**20)
                return
            for k, v in obs.items():
                rows.setdefault(k, []).append(v)
            if pos == 5 or pos % 400 == 0 or pos == len(ids):
                log(root, part, n=pos, peak=torch.cuda.max_memory_reserved()//2**20)
        if part == 'cal':
            check(stream.n == 2*len(ids), 'Calibration count')
            stream.fit()
        check(pos == PLAN[part] and digest_state(p.net.state_dict()) == WEIGHT and
              digest_state(p.backbone.state_dict()) == backbone, 'Identity drift')
        sha = atomic_npz(root/(part+'.npz'), names=np.asarray(names), **{k: np.concatenate(v) for k,v in rows.items()})
        results[part] = dict(n=pos, sha=sha, exact=True)
    atomic(root/'COMPLETE.json', dict(identity=m['identity'], results=results))
    log(root, 'complete', identity=m['identity'])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--smoke', action='store_true')
    run(**vars(p.parse_args()))
