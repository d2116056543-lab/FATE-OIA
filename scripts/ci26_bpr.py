"""Source-held-out boundary correction from a single purchased two-pole measurement."""
import numpy as np

from ci26_net_gate import logit, ref, ridge, sigmoid, standardize


def project(m,pre,gain):
    # pre is log odds of a beneficial flip relative to the F1 decision price.
    # Both new support and positive net value are necessary. Never round-trip a
    # calibrated probability through the raw, coupled action decoder.
    sign = np.where(m>=0,-1.,1.)
    clearance = np.minimum(gain,pre+gain)
    length = np.where(gain>0,np.clip(abs(m)+.32*clearance,0.,1.5),0.)
    step = sign*length
    flip = (clearance>0) & ((m+step>=0)!=(m>=0))
    return np.where(flip,step,0.),flip


def continue_value(fit,probe,net):
    if len(net)!=len(fit) or len(net)<30 or not np.isfinite(net).all():
        raise ValueError('Invalid continuation feedback')
    z = standardize(np.concatenate([fit,probe]),np.arange(len(fit)))
    x = np.c_[np.ones(len(z)),z]
    return x[len(fit):]@ridge(x[:len(fit)],net,150.)


def donors(m,groups):
    order = np.argsort(m,kind='stable')
    width = np.unique(groups,return_counts=True)[1].max()+1
    ix = np.arange(len(m))[:,None]+np.arange(-width,width+1)
    cand = order[ix.clip(0,len(order)-1)]
    gap = abs(m[order,None]-m[cand])
    gap[groups[order,None]==groups[cand]]=np.inf
    closest = np.empty(len(m),int)
    closest[order] = cand[np.arange(len(m)),gap.argmin(1)]
    return closest, np.isfinite(gap.min(1))[np.argsort(order)]


def fit_and_score(x,fit,rows,y,groups,details=False):
    if (y.shape!=(len(fit),25) or y.dtype!=bool or set(groups[fit])&set(groups[rows])
            or 'y' in x or 'label' in x or np.any(x['labels'][:,0]>=4) or np.any(x['labels'][:,1]<4)):
        raise ValueError('Labels, source identity or permissions are wrong')
    m,z = x['m'].astype(float),x['z'].astype(float)
    old = m>=0
    f,den = ref(y,old[fit])
    g = np.repeat([2*(y[:,s]&old[fit,s]).sum()/max(1,den[s].sum())
                   for s in (slice(4),slice(4,None))],[4,21])
    pre_features = np.c_[np.ones(len(m)),standardize(z.clip(-9,9),fit)]
    out = {k:np.zeros((len(rows),25),bool) for k in
           ('live','pre','plain','negative','sham','alien','zero','reverse','no_pair','legacy','margin')}
    diag = {k:np.zeros((len(rows),2)) for k in ('pre_need','post_need','change','step','price','alien_ok')}
    # Each image buys a single shared measurement. The two grants are independent.
    for j in range(25):
        t = int(j>=4)
        eligible = (x['labels'][:,t]==j) & x['valid']
        r = np.flatnonzero(eligible[rows])
        tr = np.flatnonzero(eligible[fit])
        if not len(r) or len(tr)<12 or den[j]<10:
            continue
        a,b = fit[tr],rows[r]
        side = old[:,j]
        orient = np.where(side,-1.,1.)
        signed = orient*z[:,j]
        need = (side[fit]!=y[:,j]).astype(float)
        # Shared initial bias correction and the content-free case use identical inputs.
        prior = signed+pre_features@logit(pre_features[fit]*orient[fit,None],need,signed[fit],180.)*orient
        threshold = np.where(side[b],1.-.5*min(f[j],g[j]),.5*max(f[j],g[j])).clip(.001,.999)
        price = np.log(threshold/(1.-threshold))
        base = prior[b]-price
        can = abs(m[b,j])<1.5
        out['pre'][r,j] = can & (base>0)
        out['margin'][r,j] = can & (signed[b]>price)
        out['legacy'][r,j] = (m[b,j]+x['prior'][b,t]>=0)!=side[b]
        diag['pre_need'][r,t],diag['price'][r,t] = sigmoid(prior[b]),threshold
        # Within class/side, compare near-equal margins, different sources, opposite needs.
        order = np.argsort(m[a,j],kind='stable')
        h,k = order[:-1],order[1:]
        mask = ((side[a[h]]==side[a[k]]) & (groups[a[h]]!=groups[a[k]]) &
                (abs(m[a[h],j]-m[a[k],j])<=.15) & (need[tr[h]]!=need[tr[k]]))
        l,u = h[mask],k[mask]
        def train(kind,paired):
            raw = x[kind][a].astype(float)
            w = ridge(pre_features[a],raw,120.)
            expected = pre_features[a]@w
            scale = (raw-expected).std(0).clip(.05)
            def transform(raw,ids):
                return ((raw-pre_features[ids]@w)/scale).clip(-4,4)*orient[ids,None]
            v = transform(raw,a)
            o,target = prior[a],need[tr]
            if paired and len(l):
                v = np.vstack((v,.5*(v[l]-v[u])))
                o,target = np.r_[o,np.zeros(len(l))],np.r_[target,target[l]]
            coef = logit(v,target,o,80.)
            def delta(other):
                return transform(x[other][b].astype(float),b)@coef
            return delta
        fn = train('live',True)
        d = fn('live')
        alt,ok = donors(m[b,j],groups[b])
        # Match the class and pre-read margin; the donor never supplies a label.
        values = dict(live=d,sham=fn('sham'),negative=fn('negative'),reverse=-d,
                      alien=np.where(ok,d[alt]*orient[b[alt]]*orient[b],0.),zero=np.zeros(len(b)),
                      plain=train('plain',True)('plain'),no_pair=train('live',False)('live'))
        for name,value in values.items():
            delta,flip = project(m[b,j],base,value)
            out[name][r,j] = flip
            if name=='live':
                diag['change'][r,t],diag['step'][r,t] = d,delta
                diag['post_need'][r,t],diag['alien_ok'][r,t] = sigmoid(prior[b]+d),ok
    if out['zero'].any() or any(not np.isfinite(a).all() for a in diag.values()):
        raise ValueError('Unanchored or nonfinite write')
    return (out,diag) if details else out
