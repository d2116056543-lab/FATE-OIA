"""Exact paired comparison of two independently trained heads, never a combined predictor."""
import argparse
from pathlib import Path
import numpy as np
from ci33_pils_verify import ID, read, cond, axis, dec, count, audit, fixed_volume, check, digest


def sign_test(delta, groups):
    inv = np.unique(groups, return_inverse=True)[1].reshape(-1)
    v = np.bincount(inv, weights=delta)
    v = v[v != 0]
    n = int(v.size)
    rng = np.random.default_rng(77404)
    greater = 0
    for _ in range(40):
        greater += int(((rng.integers(0, 2, (250, n))*2-1) @ v >= delta.sum()).sum())
    return dict(tp=int(delta.sum()), p=(greater+1)/10001, changed_prefix=n)


def split_hits(real, source):
    return dict(real_only=int((real & ~source).sum()), shared=int((real & source).sum()),
                source_only=int((~real & source).sum()))


def overlap(y, g, base, real, source, cut):
    before = base >= cut
    out = {}
    for mode, a, b in [('fixed', real >= cut, source >= cut),
                       ('quota', fixed_volume(real, before), fixed_volume(source, before))]:
        row = out[mode] = {}
        for label, sel in [('forward',0),('stop',1),('left',2),('right',3),
                           ('action',slice(4)),('reason',slice(4,25))]:
            hit = lambda bits: bits[:,sel] == y[:,sel] if mode=='fixed' else bits[:,sel] & y[:,sel]
            old, u, v = [hit(q) for q in (before, a, b)]
            gain, loss = split_hits(~old & u, ~old & v), split_hits(old & ~u, old & ~v)
            diff = (u.astype(int)-v.astype(int)).reshape(len(y),-1).sum(1)
            check(diff.sum()==gain['real_only']-loss['real_only']-gain['source_only']+loss['source_only'], 'Overlap')
            row[label] = dict(gain=gain, loss=loss, delta=sign_test(diff,g),
                              real_net=int(u.sum()-old.sum()),source_net=int(v.sum()-old.sum()))
    return out


def run(data):
    root = data/'ci29_ci33pils01'
    m, end, verified = [read(root/k) for k in ('manifest.json','COMPLETE.json','remote_verified.json')]
    check(m['identity']==end['identity']==verified['identity']==ID==digest({k:v for k,v in m.items() if k!='identity'})
          and verified['receipt']==audit.sha(root/'COMPLETE.json') and not list(root.glob('*.part')) and
          audit.sha(root/'pred.npz')==end['files']['pred.npz'], 'Not a complete PILS archive')
    _, meta, y, g, names = cond.load(data,'outer')
    cut = dec.logit(np.asarray(meta['tau']))
    z = {}
    with np.load(root/'pred.npz', allow_pickle=False) as d:
        for k, ref in [('names',names),('y',y),('tau',meta['tau'])]:np.testing.assert_array_equal(d[k],ref)
        for k in m['arms']:
            v = d[k+'_views']
            spec = dict(prior=m['prior'],groups=m['groups'],mirror=.25,reflect=dec.PI.tolist(),tau=m['tau'],
                        edges=d[k+'_edges'].tolist())
            z[k] = axis.read(v[:,0],v[:,1],spec)
            check(count(y,z[k]>=cut)==verified['scores'][k]['f1']==end['scores'][k], 'Metric replay '+k)
    r = overlap(y,g,z['original'],z['pils'],z['source'],cut)
    for i,k in enumerate(('action','reason')):
        for a,b in [('pils','real_net'),('source','source_net')]:
            s = verified['scores'][a]
            check(s['equal_tp'][i]==r['quota'][k][b] and s['corrected'][i]-s['harmed'][i]==r['fixed'][k][b], 'Ledger')
    return dict(r, identity=ID,n=len(y),prefixes=len(set(g)),sha=end['files']['pred.npz'],
                scope='Fixed counts correct and incorrect bits; quota counts TP at parent volumes. '
                      'One-sided paired prefix sign tests, 10000 draws. Per-class tests exploratory.')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,required=True)
    data=parser.parse_args().data
    report=run(data)
    audit.save(data/'ci29_ci33pils01'/'source_overlap.json',report)
    for k in ['forward','stop','left','right','action','reason']:
        print(k,report['quota'][k],report['fixed'][k]['real_net'])
