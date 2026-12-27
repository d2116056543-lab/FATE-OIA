"""Check the deliberate maximum-disagreement control against exchangeable label shuffles."""
import argparse
from pathlib import Path
import numpy as np
from ci33_mid_probe import prepare
from ci33_svcc import donors, old, rotation
from ci33_svtrain_verify import ID, read, check, audit, digest


def characterize(x, t, a, groups, reps=256):
    support = min(3,len(x.T)) if x.shape[1]==6 and a[1] in (2,3) else x.shape[1]
    code = 100*a[0].astype(int)+10*x[:,:support].sum(1)+x[:,support:].sum(1)
    sets = [np.flatnonzero(code==k) for k in np.unique(code)]
    mu = np.zeros(x.shape,float)
    for ix in sets:
        np.testing.assert_array_equal(x[ix].sum(0),t[ix].sum(0))
        mu[ix] = x[ix].mean(0)
    u = x-mu
    norm = np.sum(u*u)
    check(norm>0,'Degenerate content')
    np.testing.assert_allclose(np.sum((t-mu)**2),norm)
    # Prefix-safe permutations within the same strata, independent of reason identity.
    # All keys are zero, so the permutation repairs collisions without looking at label content.
    rng = np.random.default_rng(329510)
    ref = []
    active = [ix for ix in sets if np.any(u[ix])]
    for _ in range(reps):
        val=0.
        for ix in active:
            idx,_=rotation(np.zeros(len(ix),int),groups[ix],rng)
            val+=np.sum(u[ix]*u[ix[idx]])
        ref.append(val/norm)
    return dict(alignment=float(np.sum(u*(t-mu))/norm),null_band=np.quantile(ref,[.025,.5,.975]).tolist(),
                retained_positive=float((x&t).sum()/x.sum()),
                unchanged=int((x.any(1)&(x==t).all(1)).sum()),
                mean_component=float(np.sum(mu*mu)/x.sum()),null_replicates=reps)


def run(data):
    root=data/'ci29_ci33svtrain01'
    m=read(root/'manifest.json')
    check(m['identity']==ID==digest({k:v for k,v in m.items() if k!='identity'}) and
          audit.sha(Path(__file__).with_name('ci33_svcc.py'))==m['source']['ci33_svcc.py'],'Wrong protocol')
    _,fit,cal,outer,labels,groups=prepare(data)
    check([digest(list(s)) for s in (fit,cal,outer)]==m['split'],'Membership')
    y=labels[fit].astype(bool); g=groups[fit]
    target,stats=donors(y,g)
    check(stats==m['donors'],'Donor replay')
    conf=y[:,4:]&(y[:,old.OWNER]!=(np.arange(21)<15))
    ret=dict(n=len(y),identity=ID,by_action=[],action_conflicts=conf.sum(0).tolist(),
             conflicts=int(conf.sum()),conflicted_images=int(conf.any(1).sum()),no_report=int((~y[:,4:].any(1)).sum()),
             scope='Fitting labels only. Fixed action, same support count and restriction count. '
                   'Random controls are reference intervals, not tests of predictive accuracy.')
    for j in range(4):
        cols=4+np.flatnonzero(np.asarray(old.OWNER)==j)
        x,t=y[:,cols],target[:,cols]
        check(int((x!=t).any(1).sum())==stats[j]['changed'],'Coverage')
        result=characterize(x,t,(y[:,j],j),g)
        ret['by_action'].append(result)
    return ret


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,required=True)
    data=parser.parse_args().data
    out=run(data)
    audit.save(data/'ci29_ci33svtrain01'/'labels.json',out)
    print(out['conflicts'],out['conflicted_images'],out['no_report'])
    for r in out['by_action']:print(r)
