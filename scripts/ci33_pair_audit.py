"""Exact cross-prefix concordance without selecting on either comparator's scores."""
import argparse
from pathlib import Path
import numpy as np
import ci30_audit as audit
import ci30_predicate as dec
import ci33_conditional as cond
import ci33_axis as axis
from ci33_moments import SETS, grammar, population
from ci33_strata import same_side


def tally(x,pos,neg):
    ref=np.sort(x[neg]); q=x[pos]
    return int(len(q)*len(ref)),int((np.searchsorted(ref,q,'left')+np.searchsorted(ref,q,'right')).sum())


def concordance(x,y,g,keep):
    pos=np.flatnonzero(keep&y); neg=np.flatnonzero(keep&~y)
    den,num=tally(x,pos,neg)
    # Subtract all pairs that could share a source. Tied scores receive half credit.
    for k in np.intersect1d(g[pos],g[neg]):
        d,n=tally(x,pos[g[pos]==k],neg[g[neg]==k]);den-=d;num-=n
    return dict(pairs=den,wins_twice=num,rate=num/(2*den) if den else None)


def compare(y,g,tau,rows):
    result={}
    for j,*rs in SETS:
        truth=y[:,j];empty=~y[:,rs].any(1)
        for tag,mask in [('all',np.ones(len(g),bool)),('empty',empty),('named',~empty)]:
            stats={}; value=dict(n=int(mask.sum()),positive=int((mask&truth).sum()),scores=stats)
            for key,z in rows.items():
                s=z[:,j];pred=s>=dec.logit(tau)[j]
                b=rows['baseline'][:,j]>=dec.logit(tau)[j]
                stats[key]=dict(**concordance(s,truth,g,mask),
                    fp=int((pred&~truth&mask).sum()),fn=int((~pred&truth&mask).sum()),
                    fixed_fp=int((b&~truth&~pred&mask).sum()),fixed_fn=int((~b&truth&pred&mask).sum()),
                    new_fp=int((~b&~truth&pred&mask).sum()),new_fn=int((b&truth&~pred&mask).sum()))
            result[f'{j}_{tag}']=value
    margins={k:z[:,2:4]-dec.logit(tau[2:4]) for k,z in rows.items()}
    result['matched']={k:same_side(y,g,margins[k],margins) for k in ['baseline','run']}
    return result


def pilot(data):
    from ci33_witness_verify import archive
    x,m,y,g,n=cond.load(data,'outer'); tau=np.asarray(m['tau'])
    _,z,q,_=archive(data/'ci29_ci33fine01',y,n,tau)
    spec=dict(groups=grammar(population(data,'outer'))[:2],mirror=.25,edges=q['edges'].tolist(),
              prior=q['prior'].tolist(),reflect=dec.PI.tolist(),tau=tau.tolist())
    final=axis.read(q['paired_native'],q['paired_flip'],spec)
    rows=dict(baseline=cond.observe(x,m)['q'],fine=z['fine_both'],plain=z['plain_both'],wrong=z['wrong_both'],
              no_action_message=z['paired'],run=final)
    return compare(y,g,tau,rows)


def test():
    rng=np.random.default_rng(9)
    for n in (1,10,150,700):
        x=rng.integers(-4,4,n);y=rng.random(n)<.5;g=rng.integers(0,30,n);keep=rng.random(n)<.7
        p,q=np.where((keep&y)[:,None] & (keep&~y)[None,:] & (g[:,None]!=g[None,:]))
        got=concordance(x,y,g,keep)
        assert len(p)==got['pairs'] and int((1+np.sign(x[p]-x[q])).sum())==got['wins_twice']


if __name__=='__main__':
    test();ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);data=ap.parse_args().data
    r=pilot(data);audit.save(data/'ci29_ci33fine01/pair_audit.json',r)
    for k in ['0_all','1_all','2_all','3_all','2_empty','3_empty']:
        print(k,r[k]['scores']['run']['pairs'], {j:round(v['rate'],6) for j,v in r[k]['scores'].items()})
    for k,v in r['matched'].items():print('matched on',k,v['all'])
