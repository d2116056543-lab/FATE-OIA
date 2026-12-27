"""Bound any common positive amplification on the pilot only. Never export a tuned scale."""
import argparse
from pathlib import Path
import numpy as np
import ci33_ratio as test
from ci33_coalitions import inputs,dec,read,audit,count
from ci33_moments import population


def envelope(y,margin,d):
    # The decisions can only change where margin + scale * d crosses zero. For >=,
    # coincident upward flips count at equality and downward flips just after it.
    pred=margin>=0
    t=(pred&y).sum(0);n=pred.sum(0)+y.sum(0)
    i,j=np.where((pred&(d<0))|(~pred&(d>0)))
    v=np.sign(d[i,j]).astype(int);scale=-margin[i,j]/d[i,j]
    assert (scale>=0.).all() and np.isfinite(scale).all()
    ix=np.lexsort((-v,scale));scale=scale[ix];i=i[ix];j=j[ix];v=v[ix]
    ends=np.unique(np.r_[0,1+np.flatnonzero((scale[1:]!=scale[:-1])|(v[1:]!=v[:-1])),len(v)])
    step=v[:,None]*np.eye(y.shape[1],dtype=int)[j]
    tp=t+np.vstack([np.zeros_like(t),np.cumsum(step*y[i],axis=0)])[ends]
    den=n+np.vstack([np.zeros_like(n),np.cumsum(step,axis=0)])[ends]
    byclass=2*tp/np.maximum(den,1);score=byclass.mean(1)
    assert np.isclose(score[0],(2*t/np.maximum(n,1)).mean())
    idx=ends[1:]-1;within=np.r_[True,(scale[idx]<1.)|((scale[idx]==1.)&(v[idx]>0))]
    return dict(start=float(score[0]),upper_bound=float(score.max()),separate=float(byclass.max(0).mean()),
                ceiling_up_to_one=float(score[within].max()),
                crossings=int(len(v)),breakpoints=int(len(np.unique(scale))))


def selftest():
    gen=np.random.default_rng(417)
    for size in [2,5,15,35,100]:
        y=gen.random((size,4))<.4;m=gen.integers(-3,4,y.shape);d=gen.integers(-2,3,y.shape)
        if size==2:d.fill(0)
        points=np.unique(np.r_[0.,1.,-m[d!=0]/d[d!=0]]);points=points[points>=0]
        trials=np.r_[points,(points[1:]+points[:-1])/2,points[-1]+1.]
        a=m[None]+trials[:,None,None]*d[None]>=0
        scores=(2*(y[None]&a).sum(1)/np.maximum(1,y.sum(0)+a.sum(1))).mean(1)
        got=envelope(y,m,d)
        assert np.isclose(got['upper_bound'],scores.max()) and np.isclose(got['ceiling_up_to_one'],scores[trials<=1.].max())


def diagnose(root):
    raw,z,y,g,tau,_,source=inputs(root,'outer');m=test.estimate(population(root,'outer'))
    spec=read(root/'ci29_ci33fine01'/'joint_replay.json')['spec'];cut=dec.logit(tau)
    prev=read(root/'ci33_ratio_outer.json');assert prev['source']==source and prev['code']==audit.sha(Path(test.__file__))
    rows={};t=y[:,:4];margin=z[:,:4]-cut[:4]
    for mode in ['identity','role','scrambled','opposite']:
        out=test.predict(raw,z,spec,m,mode);d=out[:,:4]-z[:,:4]
        assert count(y,out>=cut)==prev['scores'][mode]['f1']
        np.testing.assert_allclose(d[:,:2],0,atol=1.e-12);d[:,:2]=0.
        row=rows[mode]=envelope(t,margin,d);row['probability']=dict()
        for flag,selected in dict(all=np.ones_like(t[:,2:]),near=abs(margin[:,2:])<.5).items():
            x=z[:,2:4][selected];truth=t[:,2:4][selected];move=d[:,2:4][selected]
            slope=float(np.mean((dec.sigmoid(x)-truth)*move))
            def loss(p):return float(np.logaddexp(0.,np.where(truth,-p,p)).mean())
            assert abs((loss(x+.001*move)-loss(x-.001*move))/.002-slope)<1.e-9
            row['probability'][flag]=dict(n=len(truth),slope=slope,delta_bce=loss(x+move)-loss(x),
                                            wrong=int(((x>=np.broadcast_to(cut[2:4],selected.shape)[selected])!=truth).sum()))
        print(mode,row)
    audit.save(root/'ci33_ratio_ceiling.json',dict(n=len(g),groups=len(set(g)),diagnostic_only=True,
               input=source,comparison=audit.sha(root/'ci33_ratio_outer.json'),code=audit.sha(Path(__file__)),
               direction='frozen two-action logit correction; constant nonnegative amplifier; no chosen scale',rows=rows))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);selftest();diagnose(p.parse_args().data)
