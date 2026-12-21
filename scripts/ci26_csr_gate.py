"""Source-disjoint first-window authorization with an exact zero-read anchor."""
import numpy as np

from ci26_factor_bank import GROUPS, OWNER, TARGET
from ci26_net_gate import logit, ref, ridge, sigmoid, standardize, utility
from fate_oia.engine.ci26_deploy import metrics, NAMES
from fate_oia.engine.ci26_eval import paired


LABELS = np.r_[TARGET, np.arange(4,25)]
ARMS = ('hi','lo','detail','hi_lo','hi_wrong','hi_alien','null')


def pair_feature(d):
    partner = np.column_stack([d[:,6+a:6+b].mean(1) for a,b in GROUPS]+[d[:,k] for k in OWNER])
    return np.stack([d,partner],2)


def learn(data,fit,rows,labels,modes):
    # Only labels of fit are an argument. Counterfactual arms reuse the hi coefficients.
    z,m,p = [data[key][:,LABELS].astype(float) for key in ('z','m','p')]
    old = m>=0
    if labels.shape!=(len(fit),25) or np.intersect1d(fit,rows).size:
        raise ValueError('Invalid fitting rows')
    y = labels[:,LABELS]
    f,den = ref(y,old[fit])
    valid = (p[rows]>0)&(p[rows]<1)&(den>=10)
    predictions = {k:np.zeros((len(rows),len(LABELS)),dtype=bool) for k in (*modes,'pre')}
    features = {k:pair_feature(data[k].astype(float)) for k in modes}
    for j in range(len(LABELS)):
        t = m[:,j].clip(-6,6)
        a = np.column_stack([np.ones(len(t)),standardize(np.c_[t,abs(t),np.sign(t),data['price']],fit)])
        pre = z[:,j]+a@logit(a[fit],y[:,j],z[fit,j],12.)
        def approve(d,posterior):
            flip = ((m[rows,j]+d>=0)!=old[rows,j])
            return valid[:,j]&flip&(utility(f[j],den[j],old[rows,j],sigmoid(posterior))>0)
        predictions['pre'][:,j] = approve((pre[rows]-z[rows,j]).clip(-1.5,1.5),pre[rows])
        for src in ('hi','lo','detail'):
            if src not in modes:
                continue
            # Scale without subtracting an expected offset at inference. At d=0
            # both features vanish; no intercept or pre-only change is permitted.
            scale = features[src][fit,j].std(0).clip(.05)
            w = logit((features[src][fit,j]/scale).clip(-5,5),y[:,j],pre[fit],24.)
            for key in modes:
                if (key if key in ('lo','detail') else 'hi')==src:
                    d = ((features[key][rows,j]/scale).clip(-5,5)@w).clip(-1.5,1.5)
                    predictions[key][:,j] = approve(d,pre[rows]+d)
    return predictions,f,den


def route(data,fit,rows,labels,src):
    m = data['m'][:,LABELS].astype(float)
    old = m>=0
    ix = np.stack([abs(m[:,6+lo:6+hi]).argmin(1)+6+lo for lo,hi in GROUPS],1)
    groups,inv = np.unique(src[fit],return_inverse=True)
    if len(groups)<5 or set(groups)&set(src[rows]):
        raise ValueError('Insufficient disjoint sources')
    reward = np.zeros((len(fit),6))
    for i in range(5):
        a,b = inv%5!=i, inv%5==i
        pred,f,n = learn(data,fit[a],fit[b],labels[a],('hi',))
        value = pred['hi']*utility(f,n,old[fit[b]],labels[b][:,LABELS])
        reward[b] = value[:,:6]/4+np.take_along_axis(value,ix[fit[b]],1)/21
    values = np.zeros((len(rows),6))
    for k in range(6):
        u = m[:,k].clip(-5,5)
        v = m[np.arange(len(m)),ix[:,k]].clip(-5,5)
        features = np.c_[u,v,abs(u),abs(v),np.exp(-abs(u)*4),np.exp(-abs(v)*4),data['price']]
        a = np.c_[np.ones(len(m)),standardize(features,fit)]
        values[:,k] = a[rows]@ridge(a[fit],reward[:,k],400.)
    reachable = abs(m)<=1.5
    values[~(reachable[:,:6]|np.take_along_axis(reachable,ix,1))[rows]] = -np.inf
    k = values.argmax(1)
    return k,ix[rows,k],values.max(1)>0,reward.mean(0)


def summarize(data,n,src,seed):
    y = data.pop('y').astype(bool)
    fit,rows = np.arange(n),np.arange(n,len(y))
    k,r,use,reward = route(data,fit,rows,y[fit],src)
    approved,_,_ = learn(data,fit,rows,y[fit],ARMS)
    if data['null'].any() or approved['null'].any():
        raise RuntimeError('Null input changed a prediction')
    old = data['m'][rows]>=0
    m = data['m'][rows][:,LABELS]
    correct = y[rows][:,LABELS]
    z = data['z'][rows][:,LABELS]
    signed = 2.*correct-1
    modes = {}
    masks = {}
    def apply(mask,buy):
        changed = np.zeros_like(old)
        for chosen in (k,r):
            changed[np.arange(len(k)),LABELS[chosen]] = buy & mask[np.arange(len(k)),chosen]
        return old^changed
    for key,mask in approved.items():
        modes[key] = apply(mask,use)
        modes['forced_'+key] = apply(mask,np.ones_like(use))
    for key in ARMS:
        raw = (m+data[key][rows]>=0)!=(m>=0)
        modes['direct_'+key] = apply(raw,use)
        masks[key] = raw
    modes['zero'] = old
    out = {}
    for key,b in modes.items():
        report = metrics(y[rows],b)
        for name,sl in [('act',slice(4)),('exp',slice(4,None))]:
            pos = b[:,sl]&~old[:,sl]
            neg = ~b[:,sl]&old[:,sl]
            gt = y[rows,sl]
            counts = np.stack([pos & gt,pos & ~gt,neg & ~gt,neg & gt]).sum(1)
            report[name] = counts.sum(1).tolist()
            report[name+'_by_class'] = counts.T.tolist()
        out[key] = report
        if not key.startswith('forced'):
            print(key,*(round(report[j],6) for j in NAMES),report['act'],report['exp'],flush=True)
    effects = {}
    for key in ('null','lo','hi_lo','hi_wrong','hi_alien','detail'):
        gap = signed*(data['hi'][rows]-data[key][rows])
        loss = lambda v: np.logaddexp(0.,-signed*(z+data[v][rows]))
        improvement = loss(key)-loss('hi')
        entry = {}
        for name,sl in [('act',slice(6)),('exp',slice(6,None))]:
            for category,flag in [('all',np.ones_like(correct)),('near',abs(m)<=.5),
                                  ('miss',(m<0)&correct),('false_alarm',(m>=0)&~correct)]:
                mask = flag[:,sl]
                v,g = gap[:,sl][mask],improvement[:,sl][mask]
                entry[name+'_'+category] = [len(v),float(v.mean()) if len(v) else None,float(g.mean()) if len(g) else None]
        effects[key] = entry
    controls = {'live':modes['hi'],**{k:modes[k] for k in ('zero','pre','lo','hi_lo','hi_wrong','hi_alien','detail')}}
    ci = paired(y[rows],controls,src[rows],2000,seed)
    return dict(scores=out,intervals=ci,effects=effects,stopped=int((~use).sum()),
                group_count=np.bincount(k[use],minlength=6).tolist(),oof=reward.tolist(),
                initial_edits={k:mask.sum(0).tolist() for k,mask in masks.items()})
