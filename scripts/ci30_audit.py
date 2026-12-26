"""Paired audit and immutable single-network readout settings. No development-set fitting."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import ci30_predicate as layer

PILOT = '89daeb820e76f5e4f9139507257819aabc804583861e15447186146fc9e3543e'
FINAL = 'd4b146d47a90cc3c2931facacbda852e295bde06363dc83acf4bcda729ff52b6'
BASELINE = [.7504095855744345, .7687891440501043, .48238364845706033, .6223926034502199]
STATES = (np.arange(16)[:, None] >> np.arange(4)) & 1


def require(test, why):
    if not test:
        raise ValueError(why)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, d):
    b = json.dumps(d, indent=2, allow_nan=False, sort_keys=True).encode()
    if path.exists():
        require(b == path.read_bytes(), 'Inconsistent earlier record: '+str(path))
    else:
        tmp = path.with_suffix('.part')
        with tmp.open('xb') as fd:
            fd.write(b)
        tmp.replace(path)


def split(root, name, h, n):
    path = root/(name+'.npz')
    require(sha(path) == h, 'File hash mismatch')
    with np.load(path, allow_pickle=False) as data:
        raw = {k:data[k] for k in data.files}
    require(len(raw['names']) == len(set(raw['names'])) == n, 'Bad sample count')
    require(all(Path(s).stem.split('_')[0] == g for s,g in zip(raw['names'], raw['group'])), 'Source key mismatch')
    x = layer.inputs(raw)
    for key in ('', 'flip_'):
        z = x['flip' if key else 'z'][:, :4]
        require(np.max(np.abs(layer.marginal(x[key+'energy'], STATES) - z)) < 1.e-5, 'Inconsistent energy')
    return raw, x


def score(t, d):
    all_f = 2*t / np.maximum(d, 1)
    return np.stack([v for sl in (slice(4), slice(4, 25)) for v in
                     (all_f[..., sl].mean(-1), 2*t[..., sl].sum(-1)/np.maximum(1, d[..., sl].sum(-1)))], -1)


def evaluate(y, pred, prob, base):
    tp = (y & pred).sum(0)
    denom = y.sum(0) + pred.sum(0)
    ap, equal = [], []
    for target, p, b in zip(y.T, prob.T, base.T):
        i = np.argsort(-p, kind='stable')
        ends = np.r_[np.flatnonzero(np.diff(p[i])), len(i)-1]
        hits = target[i].cumsum()[ends]
        ap.append(float((np.diff(np.r_[0,hits])*hits/(1+ends)).sum()/max(1,hits[-1])))
        equal.append(int(target[i[:b.sum()]].sum() - target[b].sum()))
    fixed = ((pred == y) & (base != y)).sum(0)
    harm = ((pred != y) & (base == y)).sum(0)
    def tasks(s):
        return [int(sum(s[:4])), int(sum(s[4:]))]
    return dict(f1=score(tp, denom).tolist(), mAP=[np.mean(ap[:4]),np.mean(ap[4:])],
                equal_tp=tasks(equal), corrected=tasks(fixed), harmed=tasks(harm),
                per_label=dict(f1=(2*tp/np.maximum(1, denom)).tolist(), ap=ap, tp=tp.tolist(),
                               fp=(pred.sum(0)-tp).tolist(), fn=(y.sum(0)-tp).tolist(), equal_tp=equal,
                               corrected=fixed.tolist(), harmed=harm.tolist()))


def bootstrap(y, predictions, groups, reps):
    # One multinomial source draw is shared by all arms and both tasks.
    def counts(b):
        return np.c_[b & y, b.astype(int)+y]
    ix = np.unique(groups, return_inverse=True)[1].reshape(-1)
    n = int(ix.max()+1)
    mat = np.zeros((n, 50*len(predictions)))
    np.add.at(mat, ix, np.column_stack([counts(b) for b in predictions]))
    rng = np.random.default_rng(30197)
    results = []
    for pos in range(0, reps, 125):
        w = rng.multinomial(n, np.full(n, 1./n), size=min(125, reps-pos))
        p = (w @ mat).reshape(len(w), -1, 50)
        results.append(score(p[:, :, :25], p[:, :, 25:]))
    scores = np.concatenate(results)
    return np.percentile(scores[:, 1:] - scores[:, :1], [2.5, 97.5], axis=0).transpose(1, 2, 0).tolist()


def report(root, version):
    meta, finish = [json.loads((root/s).read_bytes()) for s in ('manifest.json', 'COMPLETE.json')]
    pilot = meta['mode'] == 'pilot'
    require(meta['mode'] in ('pilot', 'full') and meta['mode'] == finish['mode'] and finish['exact'] and
            meta['parent'] == finish['parent'] == (PILOT if pilot else FINAL) and meta['single_model'] and
            not any(meta[k] for k in ('independent_test', 'training', 'feature_cache', 'labels_in_predict')) and
            meta['script'] == finish['script'] and meta['mirror'] == .25 and np.array_equal(meta['states'], STATES),
            'Not the agreed single-model replay')
    r, key = ('cal', 'outer') if pilot else ('trainref', 'development')
    a, first = split(root, r, finish['files'][r+'.npz'], 1312)
    require('y' not in a or pilot, 'Training reference must be label-free')
    ref = layer.reference(first, meta)
    save(root/('ref_'+version+'.json'), ref)
    raw, x = split(root, key, finish['files'][key+'.npz'], 3124 if pilot else 4572)
    require(not set(a['names']) & set(raw['names']) and np.array_equal(raw['tau'], a['tau']) and
            np.array_equal(a['tau'], ref['tau']), 'Membership or threshold changed')
    if pilot:
        require(not set(a['group']) & set(raw['group']), 'Source overlap')
    y = raw['y'].astype(bool)
    scores = layer.decode(x, ref)
    small = layer.decode({k:v[:1] for k,v in x.items()}, ref)
    require(all(np.isfinite(s).all() and np.allclose(s[:1],small[k],atol=1e-12,rtol=0.) for k,s in scores.items()),
            'Batch-sensitive or invalid score')
    prob = {k:layer.sigmoid(z) for k,z in scores.items()}
    pred = {k:p >= raw['tau'] for k,p in prob.items()}
    base = pred['base']
    require(np.array_equal(pred['no_write'][:, :4], base[:, :4]) and
            np.array_equal(pred['live'][:, 4:], pred['no_write'][:, 4:]), 'Path leak')
    require(np.array_equal(scores['signed'][:, :4], scores['no_r'][:, :4]) and
            np.array_equal(scores['signed'][:, 4:], scores['no_a'][:, 4:]) and
            np.array_equal(scores['no_a'][:, :4], scores['base'][:, :4]) and
            np.array_equal(scores['no_r'][:, 4:], scores['mirror_only'][:, 4:]), 'Circular feedback')
    table = {k:evaluate(y, v, prob[k], base) for k,v in pred.items()}
    if not pilot:
        require(np.allclose(table['base']['f1'],BASELINE,rtol=0,atol=1.e-13), 'Not the 0.750410 base')
    for k, row in table.items():
        print(k, np.round(row['f1'], 6), np.round(row['mAP'], 6), row['equal_tp'],
              row['corrected'], row['harmed'], flush=True)
    keys = ['base', 'live', 'plain', 'signed', 'mirror_only', 'wrong_side', 'wrong_polarity', 'native_reason']
    intervals = bootstrap(y, [pred[k] for k in keys], raw['group'], 4000)
    for k, ci in zip(keys[1:], intervals):
        table[k]['delta_ci'] = ci
    details = dict(n=len(y), groups=len(set(raw['group'])), trainref=len(first['z']), mode=meta['mode'], primary='signed',
                   head=meta['parent'], source=sha(Path(layer.__file__)), audit=sha(Path(__file__)),
                   reference=sha(root/('ref_'+version+'.json')), raw=finish['files'], results=table,
                   independent_test=False, train_prefix_overlap=len(set(raw['group']) & set(a['group'])),
                   gate_mean=layer.gate(x, ref, 'live').mean(0).tolist())
    save(root/('scores_'+version+'.json'), details)
    print('CHECKED', sha(root/('scores_'+version+'.json')))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--version', required=True)
    args = p.parse_args()
    require(args.version.isalnum(), 'Bad version')
    report(args.root, args.version)
