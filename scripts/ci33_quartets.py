"""Four distinct filename prefixes per unit; no prediction-conditioned sampling."""
import numpy as np
from ci33_moments import SETS


def plan(y, groups):
    rows=[]
    for a,*ids in SETS:
        target=int(a<2)
        eligible=ids if target else ids[3:]
        rng=np.random.RandomState(821201+a)
        pools={j:[] for j in eligible}; used=set()
        valid=(y[:,a]==target)&(y[:,ids].sum(1)==1)&y[:,eligible].any(1)
        for i in rng.permutation(np.flatnonzero(valid)):
            if groups[i] in used:continue
            used.add(groups[i]);pools[eligible[int(y[i,eligible].argmax())]].append(int(i))
        while True:
            labels=sorted(pools,key=lambda j:-len(pools[j]))
            j,k=labels[:2]
            if len(pools[k])<2:break
            rows.append([a,j,k,pools[j].pop(),pools[k].pop(),pools[j].pop(),pools[k].pop()])
    return np.asarray(rows,dtype='int64').reshape(-1,7)


def validate(rows,y,groups):
    assert rows.ndim==2 and rows.shape[1]==7 and rows.dtype.kind in 'iu'
    assert (rows[:,3:]>=0).all() and (rows[:,3:]<len(y)).all()
    assert set(rows[:,0])==set(range(4))
    for a,*ids in SETS:
        subset=rows[rows[:,0]==a]; ix=subset[:,3:]
        assert len(set(groups[ix].flatten()))==ix.size
        assert (y[ix,a]==(a<2)).all() and (y[ix][:,:,ids].sum(2)==1).all()
        assert (subset[:,1]!=subset[:,2]).all()
        assert np.isin(subset[:,1:3],ids if a<2 else ids[3:]).all()
        assert y[ix,subset[:,[1,2,1,2]]].all()


def estimate(dd):
    dd=np.asarray(dd,dtype=float)
    assert dd.ndim==1 and len(dd)>1 and np.isfinite(dd).all()
    rng=np.random.RandomState(751419)
    means=dd[rng.randint(len(dd),size=(4000,len(dd)))].mean(1)
    return dict(n=len(dd),mean=float(dd.mean()),median=float(np.median(dd)),
                positive=float((dd>0).mean()),ci=np.percentile(means,[2.5,97.5]).tolist())


def contrasts(v,rows):
    # v: [unit, recipient A/B/A'/B', both matched, query matched,
    #     product matched, both swapped]. Average the two reciprocal squares.
    v=np.asarray(v,dtype=float)
    assert v.shape==(len(rows),4,4) and np.isfinite(v).all()
    sign=np.where(rows[:,0]<2,1.,-1.)
    both,q,p,wrong=(v.sum(1)*(.5*sign[:,None])).T
    joint=both-wrong; query=.5*((both-p)+(q-wrong));product=.5*((both-q)+(p-wrong))
    np.testing.assert_allclose(joint,query+product,rtol=0,atol=1.e-10)
    return dict(joint=joint,query=query,product=product,nonadditive=both-q-p+wrong)


if __name__=='__main__':
    import argparse
    from pathlib import Path
    from ci33_conditional import load
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True)
    _,_,y,g,_=load(ap.parse_args().data,'outer')
    r=plan(y,g);validate(r,y,g)
    print('distinct-prefix units per action',np.bincount(r[:,0]),'unique images',len(np.unique(r[:,3:])))
    rng=np.random.RandomState(4);image,condition=rng.normal(size=(2,len(r),4))
    a=condition[:,[2,3,0,1]];b=condition[:,[3,2,1,0]]
    v=image[:,:,None]+np.stack((a,a,b,b),2)
    for z in contrasts(v,r).values():np.testing.assert_allclose(z,0.,atol=1.e-12)
    v[:,:,:2]+=np.where(r[:,0]<2,1.,-1.)[:,None,None]
    result=contrasts(v,r);np.testing.assert_allclose(result['query'],2.)
    np.testing.assert_allclose(result['product'],0.,atol=1.e-12)
    print('PASS additive cancellation, path specificity, reflection counted once')
