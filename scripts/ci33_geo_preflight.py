"""Separate the effect of query removal from the compound owner intervention."""
import argparse
from pathlib import Path
import numpy as np
from ci33_risk_verify import PARTS, b, protocol, geometry


def preflight(data, root):
    m, receipt, _ = protocol(data, root)
    from ci33_risk_verify import verify
    prior = verify(data, root)
    b.check(prior['receipt'] == b.audit.sha(root / 'COMPLETE.json'), 'Prior audit mismatch')
    cut = b.dec.logit(m['tau'])[:4]
    out = {}
    with np.load(root / 'pred.npz', allow_pickle=False) as f:
        for part in PARTS:
            _, meta, y, groups, names = b.cond.load(data, part)
            np.testing.assert_array_equal(names, f[part+'_names'])
            np.testing.assert_array_equal(y, f[part+'_y'])
            np.testing.assert_array_equal(meta['tau'], m['tau'])
            p = prior['parts'][part]
            out[part] = dict(geometry={}, interventions={}, net=p['ledger']['net'])
            for arm in ('original', 'direction', 'permuted', 'unstrat'):
                key = part + '_' + arm + '_'
                g = geometry(f[key+'cos'], y)
                b.check(all(p['geometry'][arm][k] == v for k, v in g.items()), 'Geometry mismatch')
                out[part]['geometry'][arm] = g
                if arm not in ('original','direction'):
                    continue
                v = f[key+'views']
                def score(x):
                    return b.dec.signed_readout(x[:,0], x[:,1], f[arm+'_edges'], m['prior'])[:,:4]
                live = score(v); old = live >= cut; truth = y[:,:4]
                if arm == 'original':
                    quota = old.copy()
                def tp(x, budget):
                    return (b.fixed_volume(x, budget) & truth).astype(int)
                rows = out[part]['interventions'][arm] = {}
                for mode in ('live', 'static', 'wrong', 'field'):
                    x = v.copy()
                    if mode != 'live':
                        x[:,:,:4] = f[key+mode]
                    alt = score(x)
                    d = tp(live, old) - tp(alt, old)
                    if mode != 'live':
                        b.check(int(d.sum()) == p['details'][arm]['interventions'][mode]['factual_quota_gain'], 'Wrong quota')
                    rows[mode] = dict(factual_minus_mode=d.sum(0).tolist(),
                        common_quota_tp=tp(alt, quota).sum(0).tolist(),
                        lateral_test=b.sign_test(d[:,2:].sum(1), groups),
                        factual_error_reduction=(((alt>=cut)!=truth).sum(0)-(old!=truth).sum(0)).tolist())
                    print(part, arm, mode, rows[mode]['factual_minus_mode'], rows[mode]['common_quota_tp'])
    return dict(source=receipt['files']['pred.npz'], parts=out,
                scope='Wrong owner changes query AND direct and interaction paths. Static changes query only.')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--data',type=Path,required=True)
    args=parser.parse_args(); root=args.data/'ci29_ci33risk01'
    b.audit.save(root/'geo_preflight.json', preflight(args.data, root))
