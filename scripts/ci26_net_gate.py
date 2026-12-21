"""One-read diagnostic. Train approvals on other sources; price actual deployed flips."""
import numpy as np


def sigmoid(t):
    return np.exp(-np.logaddexp(0.,-t))


def ref(y, old):
    den = (y.astype(float)+old).sum(0)
    return 2*(y & old).sum(0)/np.maximum(1,den),den


def utility(f,den,old,p):
    # Exact change from flipping one prediction, holding all other predictions fixed.
    direction = np.where(old,-1.,1.)
    return direction*(2*p-f)/np.maximum(1.,den+direction)


def ridge(x,y,reg):
    a = x.T@x
    penalty = reg*np.eye(a.shape[0])
    penalty[0,0] = 1.e-6
    return np.linalg.solve(a+penalty,x.T@y)


def logit(x,y,offset,reg):
    b = np.zeros(x.shape[1])
    for _ in range(14):
        p = sigmoid(offset+x@b)
        w = np.maximum(1.e-5,p*(1-p))
        step = np.linalg.solve(x.T@(x*w[:,None])+reg*np.eye(len(b)),x.T@(y-p)-reg*b)
        b += step/max(1.,np.linalg.norm(step)/2.)
        if abs(step).max()<1.e-6:
            break
    return b


def standardize(x,fit):
    a = x[fit]
    return ((x-a.mean(0))/a.std(0).clip(.05)).clip(-5,5)


def fields(data,key,target,owner):
    labels = np.r_[target,np.arange(4,25)]
    groups = np.r_[np.arange(6),owner]
    m,z,p = [data[k][:,labels].astype(float) for k in ('m','z','p')]
    def local(mode):
        def v(field):
            return data[key+'_'+mode+'_'+field].astype(float)
        return np.stack([np.c_[v('a'),v('r')],v('g')[:,groups]],-1)
    pool = local('pool')
    # No subtype labels, local scores, competing-state truth or downstream outcomes at routing.
    pre = np.stack([m,abs(m),np.sign(m),pool[...,0],pool[...,1]],-1)
    ix = np.stack([np.where(owner[None]==k,abs(m[:,6:]),np.inf).argmin(1)+6 for k in range(6)],1)
    return dict(m=m,z=z,valid=(p>0)&(p<1),labels=labels,pre=pre,ix=ix,
                post={k:local(k) for k in ('live','sham','donor','swap','pool')})


def decide(x,fit,rows,y,modes):
    """Estimate the incremental local score after accounting for all pre-read predictors."""
    m,z = x['m'],x['z']
    old = m>=0
    f,den = ref(y[fit],old[fit])
    changes = {k:np.zeros((len(rows),len(f)),bool) for k in (*modes,'pre')}
    gain = np.zeros((len(rows),len(f)))
    for j in range(len(f)):
        a = np.c_[np.ones(len(m)),standardize(x['pre'][:,j],fit)]
        pre = z[:,j]+a@logit(a[fit],y[fit,j],z[fit,j],12.)
        local = x['post']['live'][:,j]
        b = ridge(a[fit],local[fit],20.)
        expected = a@b
        scale = (local[fit]-expected[fit]).std(0).clip(.05)
        def surprise(k,ids):
            return ((x['post'][k][ids,j]-expected[ids])/scale).clip(-5,5)
        w = logit(surprise('live',fit),y[fit,j],pre[fit],24.)
        def authorized(d):
            cross = (m[rows,j]+d>=0)!=old[rows,j]
            value = utility(f[j],den[j],old[rows,j],sigmoid(pre[rows]+d))
            return cross & (value>0) & x['valid'][rows,j] & (den[j]>=10)
        # Counterfactual zero local evidence: calibration alone, not an acquisition benefit.
        delta = (pre[rows]-z[rows,j]).clip(-1.5,1.5)
        changes['pre'][:,j] = ((m[rows,j]+delta>=0)!=old[rows,j]) & x['valid'][rows,j] & (den[j]>=10) & (
            utility(f[j],den[j],old[rows,j],sigmoid(pre[rows]))>0)
        for k in modes:
            d = (surprise(k,rows)@w).clip(-1.5,1.5)
            changes[k][:,j] = authorized(d)
        gain[:,j] = changes['live'][:,j]*utility(f[j],den[j],old[rows,j],y[rows,j])
    return changes,gain


def route_features(x):
    a = x['pre'][:,:6]
    r = x['pre'][np.arange(len(a))[:,None],x['ix']]
    return np.concatenate([a,r,np.exp(-np.abs(a[:,:,:1])*4),np.exp(-np.abs(r[:,:,:1])*4)],2)


def net_routes(x,fit,rows,y,sources):
    # Cross-fit the realized utility of approved flips, never the best hindsight route.
    fit = np.asarray(fit)
    _,inv = np.unique(sources[fit],return_inverse=True)
    if len(np.unique(inv))<5 or set(sources[fit])&set(sources[rows]):
        raise ValueError('Need source-disjoint approval and evaluation groups')
    reward = np.zeros((len(y),6))
    for fold in range(5):
        train,val = fit[inv%5!=fold],fit[inv%5==fold]
        _,gain = decide(x,train,val,y,('live',))
        reward[val] = gain[:,:6]/4+np.take_along_axis(gain,x['ix'][val],1)/21
    feat = route_features(x)
    scores = np.zeros((len(rows),6))
    for k in range(6):
        a = np.c_[np.ones(len(y)),standardize(feat[:,k],fit)]
        scores[:,k] = a[rows]@ridge(a[fit],reward[fit,k],400.)
    reachable = x['valid'] & (abs(x['m'])<=1.5)
    ok = reachable[:,:6] | np.take_along_axis(reachable,x['ix'],1)
    scores[~ok[rows]] = -np.inf
    return scores,reward[fit].mean(0)


def evaluate_gate(x,fit,rows,labels,sources):
    """Pass only fitting labels to the learner. Held-out labels never enter the decision path."""
    if len(labels)!=len(fit) or len(set(fit)&set(rows)) or len(set(fit))!=len(fit):
        raise ValueError('Invalid fitting subset')
    y = np.zeros_like(x['m'],dtype=bool)
    y[fit] = labels[:,x['labels']]
    net,avg = net_routes(x,fit,rows,y,sources)
    approved,_ = decide(x,fit,rows,y,tuple(x['post']))
    m = x['m'][rows]
    old = m>=0
    freq = -np.logaddexp(0.,-x['pre'][:,:6,4])
    routes = dict(original=-abs(m[:,:6])+freq[rows],centered=-abs(m[:,:6])+freq[rows]-freq[fit].mean(0),net=net)
    raw = ((m+x['post']['live'][rows,:,0]>=0)!=old)&x['valid'][rows]
    output,info = {},{}
    i = np.arange(len(rows))
    for name,score in routes.items():
        k = score.argmax(1)
        use = score.max(1)>0 if name=='net' else np.ones(len(i),bool)
        r = x['ix'][rows,k]
        counts = np.bincount(k[use],minlength=6).tolist()
        info[name] = dict(count=counts,stop=int((~use).sum()))
        for mode,change in dict(raw=raw,**approved).items():
            changed = np.zeros((len(rows),25),bool)
            for j in (k,r):
                changed[i,x['labels'][j]] = change[i,j]&use
            output[name+'_'+mode] = changed
    info['oof_net_per_group'] = avg.tolist()
    return output,info
