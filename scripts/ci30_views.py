"""One frozen SplitRead. Collect paired decisions and cross-view interventions, not features."""
import argparse
from pathlib import Path

import numpy as np
import torch
import ci29_parent as parent
from ci29_parent import check, sha


FLIP = [0, 1, 3, 2, *range(4, 13), 16, 17, 18, 13, 14, 15, 22, 23, 24, 19, 20, 21]
CAL = 'c440515a8a889624c4e939f4a075e0e14146ce894166201b39a4d9d4a42ff3d7'


def reflect(g):
    return g[:, FLIP].reshape(-1, 25, 9, 16).flip(-1).flatten(2)


def smooth(g):
    q = (g / g.sum(-1, keepdim=True)).reshape(-1, 25, 9, 16)
    pad = torch.cat([q[..., :1], q, q[..., -1:]], -1)
    return (.6 * q + .2 * (pad[..., :-2] + pad[..., 2:])).flatten(2)


@torch.no_grad()
def observe(mod, net, backbone, rgb):
    """No labels, batch statistics, external teacher or extra encoder calls."""
    h = net['local']

    def read(x, g, v):
        return mod.reader.update(mod.addon, h, x, g, v)['z']

    def view(img):
        raw = mod.driver.encode(backbone, img, mod.source)
        x = net['field'](raw)
        g, v = mod.reader.propose(h, raw, x['z'])
        out = mod.reader.update(mod.addon, h, x, g, v)
        return x, g, v, out['z'], out['energy']

    x, g, v, z, e = view(rgb)
    u, f, w, flip, ef = view(rgb.flip(-1))
    target = reflect(f)
    check(torch.equal(reflect(target), f), 'Reflection not involutive')
    a, b = smooth(g), smooth(target)
    match = (a*b).sqrt().sum(2).clamp(0., 1.)
    shifted = b.reshape(-1, 25, 9, 16).roll(8, -1).flatten(2)
    mismatch = (a*shifted).sqrt().sum(2).clamp(0., 1.)
    # Swap addresses, not the evidence values or the image coordinate system.
    other = read(x, target, v)
    reverse = read(u, reflect(g), w)
    wrong = read(x, target.reshape(-1, 25, 9, 16).roll(8, -1).flatten(2), v)
    return dict(z=z, flip=flip, glob=x['z'], flip_glob=u['z'], match=match,
                other=other, reverse=reverse, wrong=wrong, mismatch=mismatch, energy=e, flip_energy=ef)


def run(root, mode):
    from fate_oia.engine.ci26_base import OrderedImages, atomic, digest_state, log, truth
    from fate_oia.engine.train_ci26 import check_batch_names, verify_space
    from fate_oia.engine.ci27_replay import atomic_npz
    p = parent.prepare(mode)
    start = digest_state(p.net.state_dict())
    field = p.net['field']
    info = dict(mode=mode, parent=p.ck, head_state=start, public=p.public, tau=p.tau.tolist(),
                edges=(field.signs * torch.nn.functional.softplus(field.factor)).tolist(),
                states=field.states.tolist(),
                prior=p.net['field'].prior.tolist(), reflect=FLIP, single_model=True,
                script=sha(Path(__file__)), loader=sha(Path(parent.__file__)), mirror=.25,
                independent_test=False, feature_cache=False, training=False, labels_in_predict=False)
    atomic(root/'manifest.json', info)
    log(root, 'loaded', mode=mode, free_mib=verify_space(root, p.opt), head=p.ck)
    parts = [('development', p.outer, p.names, p.native, p.y, p.mirror)]
    if mode == 'pilot':
        path = Path('../ci28_bass01/cal.npz')
        check(sha(path) == CAL, 'Calibration reference changed')
        with np.load(path, allow_pickle=False) as a:
            idx = a['idx'].tolist()
            check(sorted(idx) == sorted(p.cal), 'Calibration rows')
            parts = [('cal', idx, a['names'].tolist(), np.c_[a['dense'][:, :4], a['fixed'][:, 4:]], a['y'], None),
                     ('outer', p.outer, p.names, p.native, p.y, None)]
        check(not {p.groups[i] for i in idx} & {p.groups[i] for i in p.outer}, 'Source overlap')
    else:
        path = Path('../ci28_bass01/cal.npz')
        check(sha(path) == CAL, 'Calibration reference changed')
        with np.load(path, allow_pickle=False) as c:
            idx = c['idx'].tolist()
            check(set(idx).issubset(p.fit) and len(set(idx)) == 1312, 'Not training rows')
            parts.insert(0, ('trainref', idx, c['names'].tolist(), None, None, None))
    loader = OrderedImages(p.eval_ds, p.cfg, 30, 3, parent.SEED + 1)
    hashes = {}
    for key, order, names, reference, y, mirrored in parts:
        if mode == 'full':
            loader = OrderedImages(p.ds if key == 'trainref' else p.eval_ds, p.cfg, 30, 3, parent.SEED + 1)
        rows, pos = {}, 0
        for batch in loader.order(order):
            n = check_batch_names([batch], names, pos)
            sl = slice(pos, pos + n)
            out = observe(p.mod, p.net, p.backbone, batch['image'].cuda(non_blocking=True))
            if reference is not None:
                check(np.array_equal(truth(batch).numpy(), y[sl]), 'Label mismatch')
                check(np.array_equal(out['z'].cpu().numpy(), reference[sl]), 'Native mismatch')
            if mirrored is not None:
                check(np.array_equal(out['flip'][:, :4].cpu().numpy(), mirrored[sl]), 'Mirror mismatch')
            for k, a in out.items():
                width = 16 if k.endswith('energy') else 25
                check(a.shape == (n, width) and torch.isfinite(a).all(), 'Output shape or values')
                rows.setdefault(k, []).append(a.cpu().numpy())
            pos += n
            if pos == n or pos % 600 == 0 or pos == len(order):
                log(root, 'verified', split=key, n=pos, peak_mib=torch.cuda.max_memory_reserved() // 2**20)
        check(pos == len(order) == len(set(names)), 'Incomplete split')
        groups = [p.groups[i] for i in order] if mode == 'pilot' else [Path(s).stem.split('_')[0] for s in names]
        hashes[key+'.npz'] = atomic_npz(root/(key+'.npz'), names=np.array(names), group=np.array(groups),
                                        tau=p.tau, **({} if y is None else {'y':y}),
                                        **{k:np.concatenate(v) for k, v in rows.items()})
    check(start == digest_state(p.net.state_dict()) and digest_state(p.backbone.state_dict()) == p.public,
          'Frozen model changed')
    atomic(root/'COMPLETE.json', dict(mode=mode, files=hashes, exact=True, parent=p.ck, script=info['script']))
    log(root, 'complete', files=hashes)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--mode', choices=['pilot', 'full'], required=True)
    args = parser.parse_args()
    args.root.mkdir(exist_ok=False)
    run(args.root, args.mode)
