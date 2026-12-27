"""Reachability of per-action switches, and whether a visible stratum reproduces label splits."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from ci33_boundary_pairs import paired
from ci33_full_verify import RUN, check_inputs, count
from ci33_ground_verify import OWNER, audit, axis, check, dec, load, read


def bound(y, bits, alternatives, target=.76):
    """Every alternative is a binary N x 4 action decision. No oracle is deployed."""
    assert y.dtype == bits.dtype == bool and y.shape == bits.shape and y.shape[1] == 4
    flip = np.logical_or.reduce([a != bits for a in alternatives])
    rescue = flip & (bits != y)
    add = (rescue & y).sum(0)
    drop = (rescue & ~y).sum(0)
    tp = (bits & y).sum(0)
    denom = bits.sum(0) + y.sum(0)
    def f1(a, d):
        return 2. * (tp + a) / np.maximum(1, denom + a - d)
    # At fixed class volume an additional TP needs both a reachable FN and a reachable FP.
    exchange = np.minimum(add, drop)
    f = f1(add, drop)
    recovered = np.where(rescue, y, bits)
    np.testing.assert_allclose(f, 2*(recovered & y).sum(0)/np.maximum(1, recovered.sum(0)+y.sum(0)))
    # For a fixed number of repairs in a class, repairing FNs first is optimal for F1.
    frontier = np.zeros(1)
    for k in range(4):
        n = np.arange(1 + add[k] + drop[k]); a = np.minimum(n, add[k]); d = n - a
        values = 2.*(tp[k]+a)/np.maximum(1, denom[k]+a-d)
        nxt = np.full(len(frontier)+len(values)-1, -np.inf)
        for j, v in enumerate(values):
            nxt[j:j+len(frontier)] = np.maximum(nxt[j:j+len(frontier)], frontier+v)
        frontier = nxt
    np.testing.assert_allclose(frontier[-1],f.sum())
    enough = np.where(frontier/4 >= target)[0]
    return dict(base=float(f1(0,0).mean()), oracle=float(f.mean()), fixed_volume_oracle=float(f1(exchange,exchange).mean()),
                exchange=exchange.tolist(), reachable_fn=add.tolist(), reachable_fp=drop.tolist(),
                at_risk=(flip & ~rescue).sum(0).tolist(), unreachable_errors=((bits!=y)&~flip).sum(0).tolist(),
                minimum_perfect_repairs=int(enough[0]) if len(enough) else None, target=target)


def exhaustive_check():
    rng = np.random.default_rng(928)
    for _ in range(15):
        y,b,t = rng.integers(2,size=(3,3,4)).astype(bool)
        table = bound(y,b,[t]); idx = np.where(t!=b)
        opts = np.broadcast_to(b, (2**len(idx[0]),*b.shape)).copy()
        opts[:,idx[0],idx[1]] ^= np.array(list(product([False,True],repeat=len(idx[0]))),dtype=bool)
        ok = (opts.sum(1)==b.sum(0)).all(1)
        val = (2*(opts&y).sum(1)/np.maximum(1,opts.sum(1)+y.sum(0))).mean(1)
        np.testing.assert_allclose([val.max(),val[ok].max()],[table['oracle'],table['fixed_volume_oracle']])
        if np.any(val>=.76):
            assert (opts!=b).sum((1,2))[val>=.76].min() == table['minimum_perfect_repairs']
        else:
            assert table['minimum_perfect_repairs'] is None


def analyse(spec,y,g,field,live,static=None):
    cut = dec.logit(spec['tau']); w = np.array(spec['edges'])
    def readout(v):return axis.read(v[:,0],v[:,1],spec)
    def coarse(v,z):
        # Replace only the inputs of the final lateral message, never the condition or output reasons.
        x=v.copy();x[:,:,13:]=field[:,:,13:]; out=z.copy();out[:,2:4]=readout(x)[:,2:4]
        return out
    z=readout(live); c=coarse(live,z); b=z>=cut; rows={'local':[c]}
    if static is not None:
        s=readout(static); t=coarse(static,s)
        np.testing.assert_allclose((s-t)[:,:4],(z-c)[:,:4],rtol=0,atol=2.e-12)
        rows.update(query=[s],both=[s,c,t])
    def ceiling(alts):return bound(y[:,:4],b[:,:4],[(v>=cut)[:,:4] for v in alts])
    result=dict(n=len(y),base=count(y,b),bounds={k:ceiling(v) for k,v in rows.items()},sides={})
    rng=np.random.default_rng(330615)
    raw=dec.signed_readout(field[:,0],field[:,1],w,spec['prior'],mode='mirror_only')
    for k in (2,3):
        ix=np.where(OWNER==k)[0]+4; quiet=~y[:,ix].any(1)
        obs={'annotation':quiet,'predicted':~b[:,ix].any(1),'coarse':~(raw[:,ix]>=cut[ix]).any(1)}
        signals=dict(local=z[:,k]-c[:,k],total=z[:,k],control=c[:,k]); side=result['sides'][str(k)]={}
        for tag,q in obs.items():
            r=paired(c[:,k],y[:,k],np.asarray(g),q,signals,cut[k],rng)
            changes=(z[:,k]>=cut[k])!=(c[:,k]>=cut[k]); good=(z[:,k]>=cut[k])==y[:,k]
            for name,sel in [('silent',q),('marked',~q)]:
                r[name].update(n=int(sel.sum()),true_silent=int((quiet&sel).sum()),fix=int((sel&changes&good).sum()),
                               harm=int((sel&changes&~good).sum()))
            side[tag]=r
    return result


def run(data,full):
    exhaustive_check(); out={}; seen=set()
    root=data/'ci33_ground01'; spec=read(root/'manifest.json')['spec']
    for part in ('cal','outer'):
        a=load(data,root,part); check(not seen.intersection(a['group']),'Shared source');seen.update(a['group'])
        with np.load(root/(part+'.npz'),allow_pickle=False) as f:
            np.testing.assert_array_equal(f['names'],a['names'])
            v=analyse(spec,a['y'],a['group'],f['field'],f['views'])
        assert v['base']==count(a['y'],a['live']>=dec.logit(a['tau']))
        v['sha']=audit.sha(root/(part+'.npz'));out[part]=v
    if full:
        ref=data/'ci33_jec_reference01'; h=read(ref/'verified.json');meta=read(ref/'manifest.json')
        _,y,g,names,*_=check_inputs(data,data/RUN)
        assert h['source']==audit.sha(ref/'outputs.npz') and meta['head']==audit.sha(data/RUN/'epoch_12.pth')
        with np.load(ref/'outputs.npz',allow_pickle=False) as f:
            np.testing.assert_array_equal(names,f['names'])
            v=analyse(meta['spec'],y,g,f['global'],f['live'],f['static'])
        assert v['base']==h['baseline']['f1'];v['sha']=h['source'];v['bit_mismatch']=h['bit_mismatch'];out['development']=v
    return dict(parts=out,code=audit.sha(Path(__file__)),scope='Label-assisted bounds only. Arbitrary independent binary switches '
                'at fixed thresholds, not score re-ranking. Predicted and coarse strata use historical cutoffs only. '
                'Prefix bootstrap resamples within each slice. No switch policy estimated, no inference with true groups.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--full',action='store_true')
    args=p.parse_args();out=run(args.data,args.full)
    for name,v in out['parts'].items():
        print(name,v['bounds'],flush=True)
        for k,side in v['sides'].items():
            for tag,rows in side.items():
                print(k,tag,[(r['pairs'],round(r.get('concordance',{}).get('local',-1),4),r['fix'],r['harm'])
                             for r in (rows['silent'],rows['marked'])],flush=True)
    audit.save(args.data/'ci33_ground01'/('switchroom_full.json' if args.full else 'switchroom_pilot.json'),out)
