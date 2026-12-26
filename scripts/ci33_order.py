"""Non-deployable score-order diagnostics. Never emit thresholds or conditional choices."""
import argparse
from pathlib import Path
import numpy as np
import ci30_audit as audit
import ci30_predicate as layer
import ci33_conditional as cond


def ceiling(z,y):
    order=np.argsort(-z,kind='stable');ends=np.flatnonzero(np.r_[np.diff(z[order])!=0,True])
    tp=y[order].cumsum()[ends];k=1+ends;total=y.sum()
    f=2.*tp/np.maximum(k+total,1)
    return float(f.max())


def ranking(data,split):
    x,m,y,g,n=cond.load(data,split);obs=cond.observe(x,m)
    z=obs['q'][:,:4];y=y[:,:4];margin=obs['margin'][:,:4]
    b=margin>=0;ref=(2.*(b&y).sum(0)/(b.sum(0)+y.sum(0)))
    lim=np.array([ceiling(p,t) for p,t in zip(z.T,y.T)])
    assert (lim+1.e-13>=ref).all()
    views=[z,x['z'][:,:4],x['flip'][:,[0,1,3,2]],x['glob'][:,:4],x['flip_glob'][:,[0,1,3,2]],
           x['other'][:,:4],x['reverse'][:,[0,1,3,2]],x['wrong'][:,:4]]
    cut=layer.logit(m['tau'][:4]);out=np.stack(views)>=cut
    result=dict(n=len(n),groups=len(set(g)),baseline=ref.tolist(),macro=float(ref.mean()),
                best_per_label=lim.tolist(),macro_upper_if_order_unchanged=float(lim.mean()),
                fp=(~y&b).sum(0).tolist(),fn=(y&~b).sum(0).tolist(),
                all_wrong=(out!=y).all(0).sum(0).tolist(),all_right=(out==y).all(0).sum(0).tolist(),
                gap_to_target=float(.76-ref.mean()),window={})
    for d in (.05,.1,.25,.5,1.,2.):
        can=abs(margin)<=d;best=np.where(can,y,b)
        result['window'][str(d)]=dict(errors=((y!=b)&can).sum(0).tolist(),
                    correct_at_risk=((y==b)&can).sum(0).tolist(),
                    perfect_repair_f1=float(np.mean(2.*(best&y).sum(0)/(best.sum(0)+y.sum(0)))))
    print(split,'baseline',ref,'oracle rank-preserving',lim,lim.mean(),'all_wrong',result['all_wrong'])
    return result


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);a=ap.parse_args()
    audit.save(a.data/'ci33_order.json',dict(read_only_oracle=True,deployable=False,code=audit.sha(Path(__file__)),
               **{k:ranking(a.data,k) for k in ('outer','development')}))
