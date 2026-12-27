"""Separate the action/count shortcut from actual predicate identities in the fixed donor control."""
import argparse
from pathlib import Path
import numpy as np
from ci33_mid_probe import prepare
from ci33_pils import donors, old
from ci33_pils_verify import ID, read, audit, check, digest


def conditional_means(x,action):
    count=x.sum(1)
    mu=np.zeros_like(x,dtype=float)
    upper=0
    buckets=[]
    for key in np.unique(action*10+count):
        use=(action*10+count)==key
        mu[use]=x[use].mean(0)
        if key%10==0:continue
        sizes=np.unique(x[use],axis=0,return_counts=True)[1]
        n=int(use.sum())
        # Even allowing same-prefix matches, the majority pattern has at most n-largest alternatives.
        bound=int(min(n,2*(n-sizes.max())))
        upper+=bound
        buckets.append(dict(action=int(key//10),count=int(key%10),n=n,patterns=len(sizes),
                            largest=int(sizes.max()),max_different_ignore_prefix=bound))
    return mu,upper,buckets


def measure(x,t,action):
    mu,upper,buckets=conditional_means(x,action)
    active=x.any(1)
    np.testing.assert_array_equal(t.sum(1),x.sum(1))
    np.testing.assert_allclose(conditional_means(t,action)[0],mu,atol=0.,rtol=0.)
    moved=(x!=t).any(1)
    check(int(moved.sum())<=upper,'Invalid match bound')
    a,b=x-mu,t-mu
    def ratio(top,bottom):return float(top/bottom) if bottom else None
    def cos(u,v):return ratio((u*v).sum(),np.linalg.norm(u)*np.linalg.norm(v))
    return dict(active=int(active.sum()),changed=int(moved.sum()),same=int((active&~moved).sum()),
                changed_fraction=ratio(moved.sum(),active.sum()),positive_overlap=ratio((x*t).sum(),x.sum()),
                upper_ignoring_prefix=upper,pattern_efficiency=ratio(moved.sum(),upper),
                raw_cosine=cos(x,t),conditional_cosine=cos(a,b),
                mean_energy_fraction=ratio((mu**2).sum(),(x*x).sum()),buckets=buckets)


def run(data,root):
    m=read(root/'manifest.json')
    r=read(root/'remote_verified.json')
    check(m['identity']==r['identity']==ID==digest({k:v for k,v in m.items() if k!='identity'}) and
          m['source']['ci33_pils.py']==audit.sha(Path(__file__).with_name('ci33_pils.py')) and
          r['receipt']==audit.sha(root/'COMPLETE.json'),'Identity')
    _,fit,cal,outer,labels,groups=prepare(data)
    check([digest(list(s)) for s in (fit,cal,outer)]==m['split'],'Membership')
    y=labels[fit].astype(bool)
    targets,ledger=donors(y,groups[fit])
    check(ledger==m['donors']==r['donors'],'Donors differ')
    result=[]
    for j in range(4):
        cols=4+np.flatnonzero(np.asarray(old.OWNER)==j)
        stat=measure(y[:,cols].astype(float),targets[:,cols].astype(float),y[:,j].astype(int))
        check(stat['changed']==ledger[j]['changed'] and stat['active']==ledger[j]['eligible'],'Coverage')
        result.append(stat)
        print(j,{k:v for k,v in stat.items() if k!='buckets'})
    return dict(identity=ID,source=audit.sha(root/'remote_verified.json'),code=audit.sha(Path(__file__)),
                by_action=result,n=len(y),scope='Training labels only. Bucket means use action and count, not images. '
                        'Cosines are label-vector alignments, not classifier performance or gradient similarity.')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',type=Path,required=True)
    ap.add_argument('--root',type=Path,required=True)
    args=ap.parse_args()
    audit.save(args.root/'specificity.json',run(args.data,args.root))
