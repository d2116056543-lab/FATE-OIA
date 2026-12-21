"""Train-only directional slope and pre-read F1 return. No post-hoc decision cut fitting."""
import numpy as np


def fit(m,d,y,g):
    # Conditional logistic likelihood on discordant matched pairs: label intercept cancels.
    # Form the pairs BEFORE observing which member is positive. No row is repeated per label.
    m,d,y,g = map(np.asarray,(m,d,y,g))
    if (m.shape!=d.shape or y.shape!=m.shape or m.shape!=(len(g),25) or
            not np.isfinite(m).all() or not np.isfinite(d).all() or not np.isin(y,[0,1]).all()):
        raise ValueError('Misaligned calibration rows')
    pairs = []
    for j in range(25):
        order = np.argsort(m[:,j],kind='stable')
        i = 0
        while i+1<len(order):
            a,b = order[i:i+2]
            u,v = m[a,j],m[b,j]
            if g[a]!=g[b] and (u>=0)==(v>=0) and v-u<=.10 and max(abs(u),abs(v))<=1.5:
                if y[a,j]!=y[b,j]:
                    sign = 1. if y[a,j] else -1.
                    pairs.append((j,sign*(u-v),sign*(d[a,j]-d[b,j])))
                i += 2
            else:
                i += 1
    label,gap,dx = np.asarray(pairs,float).reshape(-1,3).T
    # Partial pooling by task permits weak classes to borrow strength but not invent a sign.
    def slope(which,prior,precision):
        x,u = dx[which],gap[which]
        if not len(x) or not np.any(x):
            return 0.
        b = prior
        for _ in range(12):
            q = 1/(1+np.exp(u+b*x))
            grad = x@q-precision*(b-prior)
            curv = (x*x)@(q*(1-q))+precision
            b = float(np.clip(b+grad/curv,0.,3.))
        return b
    shared = [slope(mask,0.,1.) for mask in (label<4,label>=4)]
    weights = [slope(label==j,shared[int(j>=4)],4.) for j in range(25)]
    return dict(scale=np.asarray(weights),task=np.asarray(shared),pairs=np.bincount(label.astype(int),minlength=25))


def edit(d,scale):
    return np.clip(d*scale,-1.5,1.5)


def bins(m):
    return np.searchsorted([.375,.75,1.125],np.abs(m),side='right')


def crossed(m,d,y):
    # One cell per label, decision side and distance. Signed macro/micro F1 margins
    # are evaluated on separate approval sources, not the fitting or study rows.
    b = m>=0
    change = ((m+d)>=0).astype(int)-b.astype(int)
    f = 2*(b&y).sum(0)/np.maximum(1,b.sum(0)+y.sum(0))
    gains = np.zeros((25,2,4))
    group = bins(m)
    for sl in (slice(4),slice(4,25)):
        overall = 2*(b[:,sl]&y[:,sl]).sum()/max(1,b[:,sl].sum()+y[:,sl].sum())
        for j in np.arange(25)[sl]:
            den = max(1,b[:,j].sum()+y[:,j].sum())
            impacts = np.stack([(2*y[:,j]-ref)*change[:,j] for ref in (f[j],overall)])
            for side in range(2):
                for k in range(4):
                    keep = (b[:,j]==side)&(group[:,j]==k)&(np.abs(m[:,j])<=1.5)
                    value = impacts[:,keep].sum(-1)
                    if min(value)>0 and np.count_nonzero(change[keep,j])>=3:
                        gains[j,side,k] = value[0]*len(m)/(den*(keep.sum()+16))
    return gains


def ask(m,gains):
    if m.ndim!=2 or m.shape[1]!=25 or gains.shape!=(25,2,4):
        raise ValueError('Expected 25 labels and a [25,2,4] price table')
    value = gains[np.arange(25), (m>=0).astype(int),bins(m)]
    value = np.where(np.abs(m)<=1.5,value,0.)
    result = np.zeros_like(m,bool)
    for sl in (slice(4),slice(4,25)):
        rows = np.arange(len(m))
        j = np.arange(25)[sl][np.argmax(value[:,sl],axis=1)]
        result[rows,j] = value[rows,j]>0
    return result
