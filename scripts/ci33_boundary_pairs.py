"""Does a predicate correction rank nearly tied actions across source prefixes?"""
import argparse
from pathlib import Path
import numpy as np
from ci33_ground_verify import load, read, audit, dec, OWNER


def paired(z, y, src, quiet, features, cut, rng):
    take = np.abs(z - cut) <= .75
    p, n = np.where(take & y)[0], np.where(take & ~y)[0]
    i, j = np.where((np.abs(z[p, None] - z[n]) <= .10) & (src[p, None] != src[n]))
    a, b = p[i], n[j]
    assert np.all(y[a] & ~y[b]) and np.all(src[a] != src[b])
    masks = dict(all=np.ones(len(a), bool), silent=quiet[a] & quiet[b],
                 marked=~quiet[a] & ~quiet[b], cross=quiet[a] != quiet[b])
    assert np.all(sum(v.astype(int) for k, v in masks.items() if k!='all') == 1)
    names = list(features)
    x = np.column_stack([features[k] for k in names])
    win = .5 + .5*np.sign(x[a]-x[b])
    res = {}
    for key, use in masks.items():
        if not use.any():
            res[key] = dict(pairs=0)
            continue
        rows = np.unique(np.r_[a[use], b[use]])
        out = res[key] = dict(pairs=int(use.sum()), images=len(rows), prefixes=len(np.unique(src[rows])),
                              concordance=dict(zip(names, win[use].mean(0).tolist())))
        # One multiplicity per prefix, not per pair. Correlated pairs share the same weight.
        ids, inv = np.unique(np.stack([src[a[use]], src[b[use]]]),return_inverse=True)
        left, right = inv.reshape(2, -1)
        ix = [names.index(k) for k in ['local', 'total', 'control']]
        target = win[use][:, ix]
        v = []
        for _ in range(10):
            counts = rng.multinomial(len(ids), np.ones(len(ids))/len(ids), size=100)
            w = (counts[:,left]*counts[:,right]).astype(float)
            m = w.sum(1, keepdims=True)
            v.append((w @ target)[m[:,0]>0]/m[m[:,0]>0])
        boot = np.concatenate(v)
        out['valid_resamples'] = len(boot)
        if len(boot):
            gap = np.c_[boot[:,0], boot[:,1]-boot[:,2]]
            out['local_ci'], out['total_vs_control_ci'] = np.quantile(gap,[.025,.975],axis=0).T.tolist()
    return res


def run(data):
    root = data/'ci33_ground01'
    spec = read(root/'manifest.json')['spec']
    w = np.asarray(spec['edges']); rng = {k:np.random.default_rng(330672+i) for i,k in enumerate(['with_global','raw'])}
    result = {}; seen = set()
    for part in ['cal', 'outer']:
        r = load(data, root, part); y = r['y']; g = np.asarray(r['group'])
        assert not seen.intersection(g); seen.update(g)
        with np.load(root/(part+'.npz'),allow_pickle=False) as f:
            np.testing.assert_array_equal(f['names'],r['names'])
            def bare(key):
                v = f[key].astype(float)
                return dec.signed_readout(v[:,0],v[:,1],w,spec['prior'],mode='mirror_only')
            a, field = bare('views'), bare('field')
        global_msg = np.logaddexp(0,field[:,4:]) @ w.T
        vote = (np.logaddexp(0,a[:,4:]) - np.logaddexp(0,field[:,4:]))
        common = vote @ w.T
        control = a[:,:4]+global_msg
        np.testing.assert_allclose(control+common, r['live'][:,:4], atol=2.e-12, rtol=0)
        out = result[part] = {'with_global':{},'raw':{}}
        for k in [2,3]:
            quiet = ~y[:,4:][:,OWNER==k].any(1)
            pos = vote @ w[k].clip(min=0); neg = vote @ w[k].clip(max=0)
            np.testing.assert_allclose(pos+neg,common[:,k],atol=1.e-12)
            signals = dict(local=common[:,k],support=pos,restriction=neg,wrong=common[:,5-k],
                           total=r['live'][:,k],control=control[:,k],global_vote=global_msg[:,k])
            for name,ref in [('with_global',control),('raw',a)]:
                out[name][str(k)] = paired(ref[:,k],y[:,k],g,quiet,signals,dec.logit(r['tau'])[k],rng[name])
    return dict(results=result,source={s:audit.sha(root/(s+'.npz')) for s in result},
                rule='Match on raw action + global reason message, then on raw action alone as a sensitivity check. '
                     'Control in both comparisons = raw action + global reason message. Both within .75 logit of fixed cutoff, '
                     'difference <=.10; opposite truths, distinct prefixes. Ties count half. '
                     '1000 prefix bootstrap draws per slice. Earlier action path still uses local evidence. '
                     'Not independent experiments or deployed cutoffs; no inference uses true groups.')


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data',type=Path,required=True); d=p.parse_args().data
    r=run(d); first=d/'ci33_ground01'/'boundary_pairs.json'
    if first.exists():
        assert read(first)['results']=={k:v['with_global'] for k,v in r['results'].items()}
    audit.save(d/'ci33_ground01'/'boundary_pairs_sensitivity.json',r)
    for part,rows in r['results'].items():
        for method, sides in rows.items():
            for k,t in sides.items():
                for name,s in t.items():
                    if name in ('silent','marked'):
                        print(part,method,k,name,s['pairs'],s.get('images'),np.round(list(s.get('concordance',{}).values()),4),
                              np.round(s.get('local_ci',[]),4),np.round(s.get('total_vs_control_ci',[]),4))
