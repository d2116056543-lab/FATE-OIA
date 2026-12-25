"""Frozen FCRD replay, isolating feedback on queries, cell membership and mixing weights."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn


def require(ok, message):
    if not ok:
        raise ValueError(message)


def plan_controls(arm, x, donor):
    signal = x['feedback']
    q, s, addr = arm.plan(x, signal)
    _, wrong_s, wrong_addr = arm.plan(x, signal[donor])
    mask = torch.zeros_like(s, dtype=torch.bool).scatter_(1, addr, True)
    # Pair ith selected address with ith nonselected address in cyclic row-major order.
    candidates = (addr[:, :1] + 72 + torch.arange(144, device=s.device)) % 144
    outside = candidates[~mask.gather(1, candidates)].reshape(len(s), 128)[:, :16]
    require(not mask.gather(1, outside).any(), 'Overlapping negative control')
    # Keep the genuine score function and recompute only on the counterfactual set.
    return (q, s, addr), (q, wrong_s, addr), (q, s, wrong_addr), outside


@torch.no_grad()
def run(root, source):
    from fate_oia.engine.ci26_base import (OrderedImages, atomic, digest_state, file_sha256, load,
        log, make_base, object_sha256, seed_all, truth)
    from fate_oia.engine.ci27_data import data, load_plan, split_indices
    from fate_oia.engine.ci27_replay import atomic_npz
    from fate_oia.engine.train_ci26 import source_id, shuffled, check_batch_names

    parent = Path('../ci28_fcrd01')
    m = json.loads((parent/'manifest.json').read_bytes())
    end = json.loads((parent/'COMPLETE.json').read_bytes())
    scan = Path('../ci27_scan01/data.json')
    require(file_sha256(source) == m['script'] and m['identity'] == end['identity'] and
            not end['test'] and not end['smoke'] and file_sha256(parent/'last.pth') == end['checkpoint'] and
            file_sha256(parent/'outer.npz') == end['files']['outer'] and m['scan'] == file_sha256(scan) and
            source_id() == m['source'], 'Unverified parent')
    spec = importlib.util.spec_from_file_location('trained_reader', source)
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    cfg, opt, ds, _ = data()
    seed_all(m['seed'])
    dino = make_base(cfg, opt).foundation.dino.eval().requires_grad_(False)
    ck = load(parent/'last.pth')
    require(digest_state(dino.state_dict()) == end['backbone'] == ck['backbone'] and
            ck['identity'] == m['identity'] and ck['step'] == 1556, 'State mismatch')
    model = nn.ModuleDict({'coarse':reader.Coarse(torch.tensor(m['priors']),torch.ones(16)),
                           'live':reader.Read(), 'plain':reader.Read()}).cuda().eval()
    model.load_state_dict(ck['model'])
    require(digest_state(model.state_dict()) == end['weights'], 'Weights changed')
    g, split = load_plan(scan,ds)
    group = np.unique(g, return_inverse=True)[1].reshape(-1)
    ids = shuffled(split_indices(g, split, 4)[2], 23275)
    with np.load(parent/'outer.npz', allow_pickle=False) as orig:
        old = {k:orig[k] for k in ('idx','names','y','group','base','live','addr','donor_addr','donor','wrong_route')}
    require(ids == old['idx'].tolist() and len(ids) == 3124, 'Row order')
    info = dict(script=file_sha256(Path(__file__)), source=m['source'], scan=m['scan'], test=False,
                parent=m['identity'], checkpoint=end['checkpoint'], outer=end['files']['outer'], n=len(ids),
                no_training=True, feature_cache=False, weights=end['weights'])
    key = object_sha256(info)
    root.mkdir()
    atomic(root/'manifest.json',dict(identity=key, **info))
    log(root,'start',identity=key)
    loader = OrderedImages(ds,cfg,m['batch'],4,m['seed'])
    arm = model['live']
    pos, rows = 0, {}
    for batch in loader.order(ids):
        n = check_batch_names([batch],old['names'].tolist(),pos)
        ix = slice(pos,pos+n)
        group_ids = torch.as_tensor(group[ids[ix]],device='cuda')
        raw = reader.encode(dino,batch)
        x = model['coarse'](raw.float().mean(2))
        donor = reader.nearest(x['z'].sigmoid(),group_ids)
        real, weights, membership, outside = plan_controls(arm,x,donor)
        live = arm(x,raw,real)
        other = arm(x,raw,real,donor=donor)
        both = arm(x,raw,(real[0],weights[1],membership[2]))
        for k, v in dict(y=truth(batch).bool(), group=group_ids, base=x['z'], live=live['z'], donor=other['z'],
                         addr=real[2], donor_addr=membership[2], wrong_route=both['z']).items():
            require(np.array_equal(old[k][ix], v.cpu().numpy()), 'Parent replay drift: '+k)
        # Keep all address-specific weights and footprints, replace only the patch tensor.
        neg = raw.clone()
        order = torch.arange(n,device='cuda')[:,None]
        neg[order,real[2]] = raw[order,outside]
        alt = arm(x,neg,real)
        outputs = dict(only_weights=arm(x,raw,weights)['z'], only_membership=arm(x,raw,membership)['z'],
                       nonoverlap=alt['z'], outside=outside, null_wrong=other['null'], null_outside=alt['null'],
                       null_real=live['null'], delta_wrong=other['delta'], delta_live=live['delta'])
        for k,v in outputs.items():
            require(torch.isfinite(v).all(), 'Nonfinite result')
            rows.setdefault(k,[]).append(v.cpu().numpy())
        pos += n
        if pos%600 == 0 or pos == len(ids):
            log(root,'replay', n=pos, exact=True)
    require(pos == len(ids) and digest_state(model.state_dict()) == end['weights'] and
            digest_state(dino.state_dict()) == end['backbone'], 'State drift')
    sha = atomic_npz(root/'replay.npz', idx=np.asarray(ids), **{k:np.concatenate(v) for k,v in rows.items()})
    atomic(root/'COMPLETE.json',dict(identity=key,files={'replay':sha},n=pos, test=False, weights=end['weights']))
    log(root,'complete',n=pos,exact=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--source',type=Path,required=True)
    run(**vars(parser.parse_args()))
