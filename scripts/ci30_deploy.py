"""Re-run the label-free single-model entrypoint on all RGB images and verify every output."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ci28_predict import load_model
from ci28_queryswap import CK, PRED, require
from ci30_predict import infer


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def replay(root):
    from fate_oia.engine.ci26_base import OrderedImages, atomic, digest_state, log, truth
    from fate_oia.engine.ci27_data import data
    from fate_oia.engine.ci27_replay import atomic_npz
    from fate_oia.engine.train_ci26 import check_batch_names
    from fate_oia.engine.ci26_deploy import metrics
    cfg, _, _, ds = data()
    base = Path('../ci28_splitread01')
    paired = Path('../ci29_single_full01')
    report = paired/'scores_v2.json'
    require(sha(report) == '12cb0db00eed6a4c3f565438316e08ac61da0899e9c889bf09c55f989aad078b', 'Changed audit')
    record = json.loads(report.read_bytes())
    hashes = {p.name:sha(p) for p in Path(__file__).parent.glob('*.py')}
    require(record['source'] == hashes['ci30_predicate.py'] and record['head'] == CK and
            record['raw']['development.npz'] == sha(paired/'development.npz') and
            sha(base/'reg_12.npz') == PRED, 'File identity')
    mods, net, trunk, ck = load_model(base/'reg_12.pth', Path('../dinov2_vits14_reg4_pretrain.pth'), 'cuda')
    before = [digest_state(net.state_dict()), digest_state(trunk.state_dict())]
    m = json.loads((paired/'manifest.json').read_bytes())
    require(before == [m['head_state'], m['public']] and ck['weights'] == before[0], 'Wrong checkpoint')
    with np.load(paired/'development.npz', allow_pickle=False) as a:
        z, f, names, y, tau = [a[k] for k in ('z','flip','names','y','tau')]
    with np.load(base/'reg_12.npz', allow_pickle=False) as b:
        require(all(np.array_equal(b[k],v) for k,v in (('z',z),('flip_z',f[:,:4]),('names',names),('y',y),('tau',tau))),
                'Reference drift')
    require(np.array_equal(ck['tau'],tau) and names.tolist()==[s.file_name for s in ds.samples] and
            len(set(names))==4572, 'Order or thresholds')
    # Independent closed form; softplus(r) becomes -log(1-p) for the averaged probabilities.
    pi = np.asarray(m['prior'])[:4]
    w = np.asarray(m['edges'])
    sigmoid = lambda q: 1./(1.+np.exp(-q))
    a = .75*z[:, :4].astype(float) + .25*f[:, [0,1,3,2]].astype(float)
    perm = np.r_[4:13,16:19,13:16,22:25,19:22]
    r = .75*sigmoid(z[:,4:].astype(float)) + .25*sigmoid(f[:,perm].astype(float))
    vote = -np.log1p(-r) @ w.T
    back = np.log(sigmoid(a)/pi) @ w.clip(min=0) + np.log(sigmoid(-a)/(1-pi)) @ (-w).clip(min=0)
    expected = sigmoid(np.c_[a+vote, np.log(r/(1-r))+back])
    require(np.isfinite(expected).all(), 'Invalid reference probabilities')
    cfg['data']['prefetch_factor'] = 2
    loader = OrderedImages(ds, cfg, 30, 3, 282114)
    pos = 0
    outputs = []
    log(root, 'start', head=CK, n=len(ds), weights=before)
    for batch in loader.order(list(range(len(ds)))):
        n = check_batch_names([batch], names.tolist(), pos)
        sl = slice(pos, pos+n)
        p, b = infer(mods, net, trunk, ck, batch['image'].cuda(non_blocking=True))
        require(np.array_equal(truth(batch).numpy(), y[sl]), 'Target order changed')
        gap = np.abs(p-expected[sl]).max()
        require(gap < 1e-10 and np.array_equal(b, expected[sl]>=tau), 'Scoring drift '+str((pos,gap)))
        outputs.append(p)
        pos += n
        if pos==n or pos%900==0 or pos==len(ds):
            log(root, 'checked', n=pos, peak_mib=torch.cuda.max_memory_reserved()//2**20)
    p = np.concatenate(outputs)
    result = metrics(y,p>=tau)
    scores = [result[k] for k in mods['full'].METRICS]
    require(pos == len(ds) and np.allclose(scores,record['results']['signed']['f1'],rtol=0.,atol=1.e-12) and
            before == [digest_state(net.state_dict()),digest_state(trunk.state_dict())], 'Final result mismatch')
    # The local archive already contains native outputs, labels and mirrored action logits.
    h = atomic_npz(root/'proof.npz', flip_reason=f[:,4:], bits=np.packbits(p>=tau,axis=1),
                   names_sha=np.array(hashlib.sha256(names.tobytes()).hexdigest()))
    end = dict(n=pos, bits=int(p.size), source=hashes, head=CK, frozen=before, file=h, scores=scores,
               ref=PRED, audit=sha(report), max_error=float(np.max(np.abs(p-expected))), errors=0,
               views=2, models=1, independent_test=False, training=False, feature_cache=False)
    atomic(root/'COMPLETE.json', end)
    log(root,'complete', n=pos, file=h, scores=scores, max_error=end['max_error'])


if __name__ == '__main__':
    arg = argparse.ArgumentParser()
    arg.add_argument('--root', type=Path, required=True)
    dest = arg.parse_args().root
    dest.mkdir(exist_ok=False)
    replay(dest)
