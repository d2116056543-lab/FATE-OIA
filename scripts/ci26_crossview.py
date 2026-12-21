"""Conditional novelty and source-held-out risk estimation for selected edits only."""
import numpy as np
from sklearn.model_selection import GroupKFold

from ci26_factor_bank import GROUPS,TARGET
from ci26_net_gate import logit,ref,ridge,sigmoid,standardize,utility
from ci26_path_audit import partners
from ci26_selection_gate import exact_pre
from ci26_twin import MIRROR,request,specialist


def foreign(sources):
    _,idx,n = np.unique(sources,return_inverse=True,return_counts=True)
    order = np.argsort(idx,kind='stable')
    if 2*n.max()>len(idx):
        raise ValueError('Cannot shuffle views to disjoint sources')
    out = np.empty_like(order)
    out[order] = np.roll(order,len(idx)//2)
    if (sources[out]==sources).any():
        raise ValueError('Training shuffle paired a source to itself')
    return out


def project(a,x,fit):
    center = a@ridge(a[fit],x[fit],50.)
    r = x-center
    scale = r[fit].std(0).clip(.05)
    return (r/scale).clip(-4,4),center,scale


def residual_pair(left,right,fit,matched):
    # Use a true constant as the unpenalized first coordinate, not a reason slot.
    def aug(x):
        return np.c_[np.ones(len(x)),x]
    predict_l = ridge(aug(right[matched]),left[fit],100.)
    predict_r = ridge(aug(left[fit]),right[matched],100.)
    def transform(x,y):
        return .5*((x-aug(y)@predict_l)+(y-aug(x)@predict_r))
    return transform


def candidates(x,fit,rows,y,groups,controls=True):
    if (len(set(groups[fit]) & set(groups[rows])) or 'y' in x or y.shape!=(len(fit),25)
            or y.dtype!=bool or set(x)!={'m','z','original','flipped','hint'}):
        raise ValueError('Only disjoint training labels and observed stages may enter')
    z,m = x['z'].astype(float),x['m'].astype(float)
    a = np.c_[np.ones(len(z)),standardize(z.clip(-10,10),fit)]
    pre = z+exact_pre(z,fit,np.arange(len(z)),y)
    foreign_fit = fit[foreign(groups[fit])]
    if controls:
        donors = rows[partners(m[rows],groups[rows])]
    out = {}
    for action in range(4):
        _,ids = specialist(action)
        def features(k,cols):
            return x[k][:,:,cols].reshape(len(z),-1).astype(float)
        original = features('original',ids)
        mirror = features('flipped',MIRROR[ids])
        left,_,_ = project(a,original,fit)
        right,c,s = project(a,mirror,fit)
        stages,_,_ = project(a,x['original'][:,:,action],fit)
        transform = residual_pair(left,right,fit,fit)
        live = transform(left,right)
        scale = live[fit].std(0).clip(.05)
        bank = {'innov':live}
        if controls:
            bank['wrong'] = transform(left,((features('flipped',ids)-c)/s).clip(-4,4))
            # Swapping two already averaged residuals would be a mathematical no-op.
            bank['duplicate'] = transform(left,((original-c)/s).clip(-4,4))
            bank['shuffled'] = residual_pair(left,right,fit,foreign_fit)(left,right)
            bank['no_action'] = live
            bank['no_hint'] = live
            bank['reverse_hint'] = live
        for j in [action,*ids]:
            def design(value,include,hint):
                r = (value/scale).clip(-4,4)
                # A missing spatial observation suppresses only the interaction term.
                v = np.c_[r, r*hint[:,None]]
                return np.c_[v,stages] if include and j<4 else v
            def fit_writer(v):
                return logit(v[fit],y[:,j],pre[fit,j],120.)
            h = x['hint'][:,j]
            both = design(live,True,h)
            w = fit_writer(both)
            def save(key,d):
                if key not in out:
                    out[key]=np.zeros((len(rows),25))
                out[key][:,j]=d.clip(-1.5,1.5)
            for key,value in bank.items():
                hint = h if key!='reverse_hint' else -h
                v = design(value,key!='no_action',np.zeros_like(hint) if key=='no_hint' else hint)
                beta = fit_writer(v) if key in ('shuffled','no_action','no_hint') else w
                save(key,v[rows]@beta)
            if controls:
                save('alien',both[donors[:,j]]@w)
                save('null',np.zeros(len(rows)))
    return pre[rows],out


def prices(y,old):
    f,den = ref(y,old)
    common = np.r_[np.repeat(den[:4].sum(),4),np.repeat(den[4:].sum(),21)]
    g = np.repeat([2*(y[:,sl]&old[:,sl]).sum() for sl in (slice(4),slice(4,None))],[4,21])/common.clip(1.)
    return f,den,g,common


def nominate(m,pre,d,h,stats,locked=None):
    side = m>=0
    post = pre+d
    risk = sigmoid(post)
    f,den,g,total = stats
    macro = utility(f,den,side,risk)/np.repeat([4.,21.],[4,21])
    micro = utility(g,total,side,risk)
    good = (side!=(m+d>=0)) & (micro>=0) & (macro>0) & (den>=10)
    value = np.where(good,macro,0.)
    grant,sel = request(value,locked)
    costs = np.column_stack([value[:,a]+value[:,4+lo:4+hi].max(1)
                             for a,(lo,hi) in zip(TARGET,GROUPS)])
    top = np.sort(costs,axis=1)[:,-2:]
    gap = (top[:,1]-top[:,0])/np.maximum(top[:,1],1.e-8)
    ii,j = np.where(grant)
    gidx = sel[0][ii]
    # Score only nominated rows. No re-ranking after calibration into unseen slots.
    design = np.column_stack([np.full(len(ii),4.),m[ii,j].clip(-2,2),side[ii,j],pre[ii,j].clip(-5,5),
                              d[ii,j],gap[ii],h[ii,j]*d[ii,j],np.eye(6)[gidx],np.eye(25)[j]])
    return dict(index=(ii,j),grant=grant,sel=sel,x=design,offset=post[ii,j],risk=risk)


def fit_gate(x,y,groups):
    samples = []
    used = np.zeros(len(y),int)
    for fit,rows in GroupKFold(5).split(groups,groups=groups):
        pre,bank = candidates(x,fit,rows,y[fit],groups,False)
        q = nominate(x['m'][rows],pre,bank['innov'],x['hint'][rows],prices(y[fit],x['m'][fit]>=0))
        ii,j = q['index']
        samples.append((q['x'],q['offset'],y[rows[ii],j],j>=4))
        used[rows]+=1
    if not np.all(used==1):
        raise ValueError('Incomplete held-out nominations')
    design,offset,truth,task = [np.concatenate(a) for a in zip(*samples)]
    gates = []
    for t in (False,True):
        mask = task==t
        labels = truth[mask]
        ok = min(labels.sum(),(~labels).sum())>=10
        gates.append(dict(weight=logit(design[mask],labels,offset[mask],12.) if ok else None,
                          n=int(mask.sum()),positives=int(labels.sum())))
    return gates


def challenge(x,y,groups,n):
    if y.shape!=(n,25) or n>=len(groups) or set(groups[:n]) & set(groups[n:]):
        raise ValueError('Unsealed evaluation boundary')
    gate = fit_gate({k:v[:n] for k,v in x.items()},y,groups[:n])
    fit,rows = np.arange(n),np.arange(n,len(groups))
    pre,bank = candidates(x,fit,rows,y,groups)
    m,h = x['m'][rows],x['hint'][rows]
    stats = prices(y,x['m'][:n]>=0)
    f,den,g,total = stats
    side = m>=0
    edits,diag = {},{}
    for key,d in bank.items():
        hint = h if key!='reverse_hint' else -h
        q = nominate(m,pre,d,np.zeros_like(hint) if key=='no_hint' else hint,stats)
        if key=='innov':
            fixed = q['sel']
        if key=='alien':
            edits['alien_locked'] = nominate(m,pre,d,h,stats,fixed)['grant']
        edits[key] = q['grant']
        ii,j = q['index']
        allowed = np.zeros_like(side)
        calibrated = np.zeros_like(m)
        for t,params in enumerate(gate):
            mask = (j>=4)==bool(t)
            if params['weight'] is not None:
                ix = (ii[mask],j[mask])
                calibrated[ix] = sigmoid(q['offset'][mask]+q['x'][mask]@params['weight'])
                allowed[ix] = True
        approve = allowed & (utility(f,den,side,calibrated)>0) & (utility(g,total,side,calibrated)>=0)
        if (approve & ~q['grant']).any():
            raise ValueError('Veto created a new nomination')
        edits['cal_'+key] = approve
        if key=='innov':
            diag=dict(raw=q['risk'],calibrated=calibrated,eligible=allowed,sel=fixed[0],
                      pre=pre,delta=d,f=f,den=den,g=g,total=total)
    np.testing.assert_array_equal(bank['innov'][:,4:],bank['no_action'][:,4:])
    if edits['null'].any() or edits['cal_null'].any():
        raise ValueError('Null write detected')
    return edits,diag,[{k:v for k,v in p.items() if k!='weight'} | {'supported':p['weight'] is not None} for p in gate]
