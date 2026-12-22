"""Real RGB first-read factorial control; never save a visual feature cache."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from ci26_bpr_trial import pick
from ci26_matched_read import pool, predict
from ci26_reopen import load_policy
from ci26_transport import snapshot
from fate_oia.engine.ci26_audit import matched_centers
from fate_oia.engine.ci26_base import atomic, digest_state, file_sha256, loader, prefix, replay, task_state, truth
from fate_oia.engine.ci26_deploy import metrics, NAMES, views
from fate_oia.engine.ci26_eval import save_table
from fate_oia.models.ci26_policy import margin, start


def measure(s, inst, pair, policy, st, sham):
    reader = policy.reader
    cells, sites = inst['centers'][:, 0], inst['sites'][:, 0]
    if sham:
        other, valid = matched_centers(cells, cells)
        if not valid.all():
            raise ValueError('Unavailable control')
        sites = sites - reader.center[cells] + reader.center[other]
        cells = other
    active = inst['legal']
    values = reader.purchase(s, cells[:, None], inst['op'], active, sites=sites[:, None])
    obs = policy.observe(s, st, 0, inst, active, values=values)
    compact = torch.cat((obs['content'][:, 0], obs['proposal'][:, 0].gather(1, pair)), 1)
    index = sites[..., None] + reader.offset
    if (index.flatten(1).sort(1).values.diff(dim=1) <= 0).any() or (inst['op'] != 0).any():
        raise ValueError('Inconsistent native support')
    rows = torch.arange(len(pair), device=sites.device)[:, None, None, None]
    depth = torch.arange(3, device=sites.device)[None, :, None, None]
    raw = s['raw'][rows, depth, index[:, None]].float()
    if raw.shape[1:] != (3, 2, 5, 384):
        raise ValueError('Unexpected DINO field')
    return dict(compact=compact.cpu().numpy(), **pool(raw.cpu().numpy()))


@torch.no_grad()
def collect(net, dep, pol, cfg, ds, ids, seed, role):
    rows, labels, names = [], [], []
    clock = time.monotonic()
    for cpu in loader(ds, ids, cfg, 15, 0, seed):
        names.extend(cpu['file_name'])
        s = views(net, dict(image=cpu['image'].cuda()), dep, True)
        st = start(s)
        inst, pair = pick(pol, s, st, 0)
        row = {k: v.cpu().numpy() for k, v in dict(z=st['z'], m=margin(s, st), pair=pair,
                 sites=inst['sites'][:, 0], p=s['p0']).items()}
        row.update(measure(s, inst, pair, pol, st, False))
        row.update({k+'_sham': v for k, v in measure(s, inst, pair, pol, st, True).items()})
        rows.append(row)
        if role == 'fit':
            labels.append(truth(cpu).bool().numpy())
        del s, st, inst
        if len(names) % 300 == 0 or len(names) == len(ids):
            print('MATCHED', role, len(names), round(time.monotonic()-clock, 1),
                  torch.cuda.max_memory_reserved()//2**20, flush=True)
    if names != [ds.samples[i].file_name for i in ids] or len(names) != len(set(names)):
        raise ValueError('Wrong order or duplicate row')
    return {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}, names, np.concatenate(labels) if labels else None


def trial(root, pilot, reference, dest, smoke):
    if (dest.exists() or dest.with_suffix('.npz').exists() or dest.suffix != '.json'
            or dest.parent.resolve() != root.resolve().parent):
        raise ValueError('Use a fresh external path')
    torch.cuda.set_per_process_memory_fraction(.265)
    meta, sha, cfg, ds, splits, net, dep = snapshot(root, 'base_avg04_08')
    pol, record = load_policy(pilot, meta, net, cfg, sha, dep)
    base = root/'test/base_avg04_08.npz'
    control = json.loads(reference.read_bytes())
    archive = reference.with_suffix('.npz')
    if (control['base'] != sha or control['reader'] != record or control['data'] != file_sha256(archive)
            or control['anchor'] != file_sha256(base) or control['smoke'] or control['n'] != 4572):
        raise ValueError('Unmatched parent')
    n, h, t = (300, 60, 60) if smoke else (3600, 1500, 4572)
    lookup = {ds.samples[i].file_name: i for i in splits['B']}
    test = replay.make_dataset(cfg, 'test')
    with np.load(archive, allow_pickle=False) as prev:
        hn = prev['held_names'][:h].tolist()
    specs = [(ds, [lookup[k] for k in control['fit_names'][:n]], 'fit'),
             (ds, [lookup[k] for k in hn], 'check'), (test, list(range(t)), 'test')]
    before = digest_state(task_state(net))
    blocks = [collect(net, dep, pol, cfg, obj, ids, meta['seed'], role) for obj, ids, role in specs]
    if digest_state(task_state(net)) != before or digest_state(pol.state_dict()) != record['policy']:
        raise ValueError('Frozen state changed')
    groups = [{prefix(x) for x in names} for _, names, _ in blocks]
    if len(set.union(*groups)) != sum(map(len, groups)):
        raise ValueError('Source groups overlap')
    src = np.asarray([prefix(x) for _, names, _ in blocks for x in names])
    data = {k: np.concatenate([block[k] for block, _, _ in blocks]) for k in blocks[0][0]}
    with threadpool_limits(limits=1):
        out, coef, edits, price = predict(data, blocks[0][2], src)
    # No test outcomes or diagnostic labels are loaded until all edit masks are locked.
    with np.load(archive, allow_pickle=False) as prev, np.load(base, allow_pickle=False) as b:
        np.testing.assert_array_equal(prev['a_labels'][:t], data['pair'][n+h:])
        np.testing.assert_array_equal(prev['a_sites'][:t], data['sites'][n+h:])
        np.testing.assert_array_equal(prev['names'][:t], blocks[-1][1])
        np.testing.assert_array_equal(b['names'][:t], blocks[-1][1])
        np.testing.assert_array_equal(b['p'][:t], data['p'][n+h:])
        old = np.concatenate([prev['held_old'][:h], b['b'][:t]])
        y = np.concatenate([prev['held_y'][:h], b['y'][:t]])
    np.testing.assert_array_equal(old, data['m'][n:] >= 0)
    pair = data['pair'][n:]
    scores = {}
    for role, sl in [('check', slice(h)), ('test', slice(h, None))]:
        scores[role] = {}
        for k, mask in edits.items():
            result = old.copy()
            result[np.arange(len(pair))[:, None], pair] ^= mask
            r = metrics(y[sl], result[sl])
            scores[role][k] = [r[key] for key in NAMES]
            print(role, k, np.round(scores[role][k], 6), flush=True)
    table = dest.with_suffix('.npz')
    save_table(table, dict(names=blocks[1][1]+blocks[2][1], pair=pair, price=price, sites=data['sites'][n:],
                           **out, **{'edit_'+k: v for k, v in edits.items()}))
    files = [Path(__file__), *(Path(__file__).with_name('ci26_'+k+'.py') for k in
             ('matched_read', 'bpr_trial', 'bpr', 'net_gate', 'reopen', 'transport'))]
    atomic(dest, dict(n=t, fit=n, held=h, smoke=smoke, parent=control['data'], base=sha, scores=scores,
           coefficients={k: v.tolist() for k, v in coef.items()}, archive=file_sha256(table),
           labels=np.bincount(data['pair'][:n].flatten(), minlength=25).tolist(),
           inputs={p.name: file_sha256(p) for p in files},
           scope='Common initial correction plus observation; matched first-read pilot, not an end-to-end model. '
                 'Held rows are unseen only by the additional probe; test is used for internal development.'))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for key in ('root', 'pilot', 'reference', 'dest'):
        p.add_argument(key, type=Path)
    p.add_argument('--smoke', action='store_true')
    trial(**vars(p.parse_args()))
