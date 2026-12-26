"""Verify the compact deployment receipt with NumPy, independent of the inference code."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from ci28_verify_endpoint import scores, verify as check_base


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def put(path, content):
    if path.exists():
        check(path.read_bytes() == content, 'Prior file differs: '+path.name)
    else:
        with path.open('xb') as f:
            f.write(content)


def sigmoid(x):
    return 1./(1. + np.exp(-x))


def unpack_proof(names, names_sha, packed):
    check(hashlib.sha256(names.tobytes()).hexdigest() == names_sha, 'Image order differs')
    check(packed.dtype == np.uint8 and packed.shape == (len(names),4) and
          not (packed[:,-1] & 127).any(), 'Invalid decision packing')
    return np.unpackbits(packed, axis=1)[:, :25].astype(bool)


def verify_decisions(p, tau, bits):
    check(p.shape == bits.shape and tau.shape == (25,) and np.isfinite(p).all() and
          np.array_equal(p >= tau, bits), 'Deployment decisions differ')


def pairing_control(y, base_logits, updated_logits, tau, groups):
    """Offline falsification only; donor rows never enter the inference rule."""
    from ci30_audit import bootstrap
    rng = np.random.default_rng(30198)
    _, idx = np.unique(groups, return_inverse=True)
    idx = idx.reshape(-1)
    before = sigmoid(base_logits) >= tau
    after = sigmoid(updated_logits) >= tau
    delta = updated_logits - base_logits
    real = np.asarray(scores(y, after))
    draws = []
    for _ in range(256):
        for attempt in range(1000):
            perm = rng.permutation(len(y))
            if (idx[perm] != idx).all():
                break
        else:
            raise ValueError('No source-disjoint permutation')
        draws.append(scores(y, sigmoid(base_logits + delta[perm]) >= tau))
    return dict(seed=30198, permutations=len(draws), signed=real.tolist(),
                signed_minus_mirror=(real-scores(y,before)).tolist(),
                signed_minus_mirror_ci=bootstrap(y,[before,after],groups,4000)[0],
                displaced_mean=np.mean(draws,axis=0).tolist(),
                displaced_percentiles=np.percentile(draws,[2.5,97.5],axis=0).tolist(),
                signed_minus_displaced_mean=(real-np.mean(draws,axis=0)).tolist(),
                constant_mean_shift=scores(y, sigmoid(base_logits+delta.mean(0)) >= tau),
                diagnostic_only=True)


def ap(y, value):
    order = np.argsort(-value, kind='stable')
    count = y[order].cumsum()
    last = np.r_[np.diff(value[order]) != 0, True]
    precision = count[last] / (np.flatnonzero(last) + 1.)
    return np.diff(np.r_[0,count[last]]) @ precision / max(count[-1],1)


def check_endpoint(root):
    base, raw, dest = [root/k for k in ('ci28_splitread01','ci29_single_full01','ci29_single_replay01')]
    parent = check_base(base)
    end, meta, report, run = [json.loads(p.read_bytes()) for p in
        (dest/'COMPLETE.json',raw/'manifest.json',raw/'scores_v2.json',raw/'COMPLETE.json')]
    rows = [json.loads(s) for s in (dest/'events.jsonl').read_bytes().splitlines()]
    check(rows[0]['event'] == 'start' and rows[-1]['event'] == 'complete' and
          [q['n'] for q in rows if q['event'] == 'checked'] == [30,900,1800,2700,3600,4500,4572], 'Missing events')
    check(end['models']==1 and end['views']==2 and end['bits']==114300 and end['n']==4572 and
          not any(end[k] for k in ('errors','training','independent_test','feature_cache')) and
          end['max_error']<1e-10 and not list(dest.glob('*.part')), 'Deployment status')
    check(end['ref']==sha(base/'reg_12.npz') and end['head']==sha(base/'reg_12.pth')==meta['parent'] and
          end['frozen']==[meta['head_state'],meta['public']] and
          sha(root/'dinov2_vits14_reg4_pretrain.pth')==json.loads((base/'manifest.json').read_bytes())['weight_sha'] and
          end['audit']==sha(raw/'scores_v2.json') and report['raw']==run['files'] and
          end['file']==sha(dest/'proof.npz')==rows[-1]['file'], 'Provenance')
    check(end['audit']=='12cb0db00eed6a4c3f565438316e08ac61da0899e9c889bf09c55f989aad078b' and
          end['file']=='1048f00ad4d7827f7f49856b09225b3f06471aa92d08ddde3cd18942fb89440f' and
          report['reference']==sha(raw/'ref_v2.json'), 'Unexpected archive identity')
    ref = json.loads((raw/'ref_v2.json').read_bytes())
    check(all(ref[k]==meta[k] for k in ('tau','edges','prior','parent','states')) and
          meta['mode']==run['mode']==report['mode']=='full' and meta['single_model'] and run['exact'] and
          meta['mirror']==.25 and run['parent']==report['head']==end['head'] and
          not any(meta[k] for k in ('feature_cache','training','independent_test','labels_in_predict')),
          'Unexpected evaluation protocol')
    folder = Path(__file__).parent
    check(set(end['source']) >= {'ci30_deploy.py','ci30_predict.py','ci30_predicate.py'} and
          all(sha(folder/k)==v for k,v in end['source'].items()) and meta['script']==sha(folder/'ci30_views.py') and
          meta['loader']==sha(folder/'ci29_parent.py') and run['script']==meta['script'] and
          report['audit']==sha(folder/'ci30_audit.py') and report['source']==sha(folder/'ci30_predicate.py'), 'Code drift')
    with np.load(base/'reg_12.npz', allow_pickle=False) as b, np.load(dest/'proof.npz', allow_pickle=False) as a:
        y, names, z, tau = b['y'], b['names'], b['z'].astype(float), b['tau']
        flip = np.c_[b['flip_z'],a['flip_reason']].astype(float)
        bits = unpack_proof(names, a['names_sha'].item(), a['bits'])
        check(np.array_equal(meta['tau'],tau) and flip.shape==z.shape==y.shape==(4572,25), 'Names or cutoffs')
        prob = b['p']
    edges = np.asarray(meta['edges'])
    prior = np.asarray(meta['prior'])[:4]
    mate = [0,1,2,3,4,5,6,7,8,12,13,14,9,10,11,18,19,20,15,16,17]
    a = .75*z[:,:4]+.25*flip[:,[0,1,3,2]]
    r = .75*sigmoid(z[:,4:])+.25*sigmoid(flip[:,4:][:,mate])
    pos = sigmoid(a)
    mixed = np.c_[pos,r]
    new_a, new_r = a.copy(), np.empty_like(r)
    for j in range(21):
        i = (0 if j<3 else 1 if j<9 else 2 if j in (9,10,11,15,16,17) else 3)
        w = edges[i,j]
        check(np.count_nonzero(edges[:,j])==1 and ((w>0) if j<15 else (w<0)), 'Invalid polarity')
        new_a[:,i] -= w * np.log1p(-r[:,j])
        scale = pos[:,i]/prior[i] if w>0 else (1-pos[:,i])/(1-prior[i])
        odds = (r[:,j]/(1-r[:,j])) * scale**abs(w)
        new_r[:,j] = odds / (1+odds)
    new = np.c_[sigmoid(new_a), new_r]
    verify_decisions(new, tau, bits)
    baseline = prob>=tau
    check(np.allclose(scores(y,bits),end['scores'],atol=1e-13,rtol=0.), 'Overall metrics')
    scan = json.loads((root/'ci27_scan01/data.json').read_bytes())
    check(sha(root/'ci27_scan01/data.json') == json.loads((base/'manifest.json').read_bytes())['scan'], 'Train names')
    source = lambda n: Path(n).stem.split('_')[0]
    fit = {source(n) for n in scan['names']}
    groups = np.array([source(n) for n in names])
    overlap = np.array([g in fit for g in groups])
    check(int(overlap.sum())==3161 and len(set(groups))==3914, 'Prefix groups')
    result = dict(epoch=parent['epoch'], samples=len(names), groups=len(set(groups)), matching_bits=int(bits.size),
                  proof=end['file'], max_error=end['max_error'], development=True, splits={})
    for label, mask in [('all',np.ones(len(y),bool)), ('shared_prefix',overlap), ('unseen_prefix',~overlap)]:
        record = dict(n=int(mask.sum()))
        for name, p in [('base',prob), ('mirror_only',mixed), ('signed',new)]:
            record[name]=scores(y[mask], p[mask]>=tau)
        record['delta']=np.subtract(record['signed'],record['base']).tolist()
        result['splits'][label]=record
    body = io.StringIO()
    writer = csv.writer(body, lineterminator='\n')
    writer.writerow(['label','support','before_f1','after_f1','before_ap','after_ap','delta_tp','delta_fp',
                     'fixed','harmed','tp_change_at_equal_positives','delta_f1_rank','delta_f1_volume'])
    decomposition = []
    for j in range(25):
        t, b, u = y[:,j],baseline[:,j],bits[:,j]
        def f1(pred):
            return 2*(t&pred).sum()/max(1,t.sum()+pred.sum())
        def top(p, k):
            r = np.zeros(len(p),bool)
            r[np.argsort(-p,kind='stable')[:k]] = True
            return r
        old_n, new_n = top(new[:,j],b.sum()), top(prob[:,j],u.sum())
        rank = .5*((f1(old_n)-f1(b))+(f1(u)-f1(new_n)))
        volume = f1(u)-f1(b)-rank
        decomposition.append([rank,volume])
        fixed, harmed = int(((u==t)&(b!=t)).sum()),int(((u!=t)&(b==t)).sum())
        eq = int((old_n&t).sum()-(b&t).sum())
        aps = [ap(t,v[:,j]) for v in (prob,new)]
        truth = report['results']['signed']['per_label']
        check([int((t&u).sum()),int((~t&u).sum()),int((t&~u).sum())] ==
              [truth[k][j] for k in ('tp','fp','fn')] and
              [fixed,harmed,eq]==[truth[k][j] for k in ('corrected','harmed','equal_tp')] and
              abs(aps[1]-truth['ap'][j])<1.e-12 and abs(f1(u)-truth['f1'][j])<1.e-12,'Class ledger mismatch')
        writer.writerow([['forward','stop','left','right'][j] if j<4 else 'R%02d'%(j-4),int(t.sum()),f1(b),f1(u),
                         *aps,int((u&t).sum()-(b&t).sum()),int((u&~t).sum()-(b&~t).sum()),fixed,harmed,eq,rank,volume])
    result['rank_volume'] = [np.mean(section,0).tolist() for section in (decomposition[:4],decomposition[4:])]
    mix_logits = np.c_[a,np.log(r)-np.log1p(-r)]
    final_logits = np.c_[new_a,np.log(new_r)-np.log1p(-new_r)]
    verify_decisions(sigmoid(mix_logits),tau,mixed>=tau)
    verify_decisions(sigmoid(final_logits),tau,bits)
    control = pairing_control(y, mix_logits, final_logits, tau, groups)
    put(dest/'by_class.csv',body.getvalue().encode())
    put(dest/'verified.json',json.dumps(result,indent=2,allow_nan=False).encode())
    put(dest/'pairing_control.json',json.dumps(control,indent=2,allow_nan=False).encode())
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    print(json.dumps(check_endpoint(p.parse_args().root),indent=2))
