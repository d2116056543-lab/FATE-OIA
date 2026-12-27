'''Attribution only: swap the inputs of two nonlinear maps, never deploy a hybrid.'''
import argparse
from pathlib import Path
import numpy as np
from ci33_daw_verify import b, offset, PARTS, ID


SHA = '1a1e1a8e24c12223327b7f9cd06a29b37da5db37c1c0f2ddf96816b036f955cb'
ARMS = ('original', 'stat')


def f1(y, pred):
    return 2 * (pred & y).sum(0) / np.maximum(1, pred.sum(0) + y.sum(0))


def at_volume(z, counts):
    order = np.argsort(-z, axis=0, kind='stable')
    return np.argsort(order, axis=0) < counts


def explain_gap(y, first, second, cut):
    # Average the two orders of replacing ranking and predicted positive counts.
    a, d = first >= cut, second >= cut
    f00, f11 = f1(y, a), f1(y, d)
    f10 = f1(y, at_volume(second, a.sum(0)))
    f01 = f1(y, at_volume(first, d.sum(0)))
    rank = .5 * ((f10 - f00) + (f11 - f01))
    count = .5 * ((f01 - f00) + (f11 - f10))
    np.testing.assert_allclose(rank + count, f11 - f00, rtol=0, atol=1.e-14)
    net = ((a != y).astype(int) - (d != y)).sum(0)
    support = y.sum(0)
    def summary(group):
        return dict(delta=float((f11-f00)[group].sum()/21), rank=float(rank[group].sum()/21),
                    count=float(count[group].sum()/21), net=int(net[group].sum()))
    return dict(total=summary(slice(None)), long=summary(slice(9)), side=summary(slice(9,None)),
                labels=[dict(reason=j, positives=int(support[j]), before=int(a[:,j].sum()),
                             after=int(d[:,j].sum()), net=int(net[j]), delta=float(f11[j]-f00[j]),
                             rank=float(rank[j]), count=float(count[j])) for j in range(21)])


def within(y, z):
    y = y.reshape(-1, 4, 3)
    z = z.reshape(y.shape)
    valid = y[..., :, None] & ~y[..., None, :]
    diff = z[..., :, None] - z[..., None, :]
    wins = ((diff > 0) + .5 * (diff == 0)) * valid
    pairs = valid.sum((0, 2, 3))
    return dict(n=pairs.tolist(), rate=float(wins.sum()/max(1,pairs.sum())),
                groups=(wins.sum((0, 2, 3))/np.maximum(1,pairs)).tolist())


def bridge(values):
    # First index is the receiving head, second is the source of the swapped input.
    oo, os, so, ss = [values[k] for k in ('oo', 'os', 'so', 'ss')]
    source = .5 * ((os-oo)+(ss-so))
    receiver = .5 * ((so-oo)+(ss-os))
    return dict(values=values, source=source, receiver=receiver, interaction=ss-so-os+oo,
                recovery=so-ss, reverse=os-oo)


def audit_part(m, e, f, part, data):
    _, meta, y, groups, names = b.cond.load(data, part)
    np.testing.assert_array_equal(names, f[part+'_names'])
    np.testing.assert_array_equal(y, f[part+'_y'])
    np.testing.assert_array_equal(meta['tau'], m['tau'])
    cut = b.dec.logit(m['tau'])
    mu, w = [np.asarray(m['pars'][j])[13:,1::2] for j in ('mean','coef')]
    v, spec, dx, feat, stages, pairs = {}, {}, {}, {}, {}, {}
    for arm in ARMS:
        k = arm[0]
        prefix = part+'_'+arm+'_'
        v[k], dx[k], feat[k] = [f[prefix+s] for s in ('views','delta','moments')]
        np.testing.assert_allclose(((feat[k]-mu)*w).sum(2).clip(-1.5,1.5), dx[k], atol=2.e-12, rtol=0)
        spec[k] = dict(edges=f[arm+'_edges'], prior=m['prior'], tau=m['tau'], groups=m['groups'],
                       mirror=.25, reflect=b.dec.PI)
        a, c = v[k][:,0], v[k][:,1]
        raw = b.dec.signed_readout(a,c,spec[k]['edges'],m['prior'])
        vis = b.dec.signed_readout(a,c,spec[k]['edges'],m['prior'],mode='mirror_only')
        proj = b.axis.read(a,c,spec[k])
        full = proj.copy()
        full[:,13:] += offset(v[k],spec[k],dx[k])
        b.check(b.count(y,full>=cut)==e['scores'][part][arm], 'Endpoint mismatch')
        np.testing.assert_array_equal(proj[:,13:],raw[:,13:])
        stages[k] = dict(visual=vis, signed=raw, axis=proj, mass=full)
        pairs[k] = {s:within(y[:,13:],z[:,13:]) for s,z in stages[k].items()}
    def macro(z):return float(f1(y[:,4:],z[:,4:]>=cut[4:]).mean())
    long, side = {}, {}
    for k in v:
        for j in v:
            swapped = v[k].copy()
            swapped[:,:,:2] = v[j][:,:,:2]
            via_action = b.axis.read(swapped[:,0],swapped[:,1],spec[k])
            np.testing.assert_array_equal(via_action[:,13:],stages[k]['axis'][:,13:])
            via_delta = stages[k]['axis'].copy()
            via_delta[:,13:] += offset(v[k],spec[k],dx[j])
            long[k+j], side[k+j] = macro(via_action), macro(via_delta)
            if k == j:
                np.testing.assert_array_equal(via_action,stages[k]['axis'])
                np.testing.assert_array_equal(via_delta,stages[k]['mass'])
    gaps = {s:explain_gap(y[:,4:],stages['o'][s][:,4:],stages['s'][s][:,4:],cut[4:]) for s in stages['o']}
    by_head = {k:{s:macro(z) for s,z in t.items()} for k,t in stages.items()}
    return dict(n=len(y), prefixes=len(set(groups)), stages=by_head, action_swap=bridge(long),
                moment_swap=bridge(side), gaps=gaps, wins=pairs,
                mean_shift={k:(val.mean(0)-mu).tolist() for k,val in feat.items()},
                drift_std=((feat['s']-feat['o']).mean(0)/feat['o'].std(0).clip(1.e-10)).tolist(),
                delta_corr=[float(np.corrcoef(x,z)[0,1]) for x,z in zip(dx['o'].T,dx['s'].T)])


def verify(data,root):
    m,e = [b.read(root/file) for file in ('manifest.json','COMPLETE.json')]
    b.check(m['identity']==e['identity']==ID==b.digest({k:v for k,v in m.items() if k!='identity'})
            and e['files']['pred.npz']==SHA==b.audit.sha(root/'pred.npz'), 'Unverified input')
    with np.load(root/'pred.npz',allow_pickle=False) as f:
        parts = {part:audit_part(m,e,f,part,data) for part in PARTS}
    return dict(n=3124, cal=1312, independent_test=False, parts=parts, identity=ID, source=SHA,
                verifier=b.audit.sha(Path(__file__)),receipt=b.audit.sha(root/'COMPLETE.json'),
                scope='Frozen cross-head attribution only; hybrids are not candidates for deployment.')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    args = p.parse_args()
    root = args.data/'ci29_ci33daw01'
    result = verify(args.data,root)
    b.audit.save(root/'reversal.json',result)
    for part,r in result['parts'].items():
        print(part,r['stages'],r['action_swap'],r['moment_swap'],flush=True)
