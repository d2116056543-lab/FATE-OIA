"""Fit a reason veto on out-of-source, already nominated edits, not all 21 slots."""
import numpy as np
from sklearn.model_selection import GroupKFold

from ci26_net_gate import logit, ref, sigmoid, standardize
from ci26_path_audit import partners
from ci26_twin import propose, request


def inputs(x, rows, fit, sources):
    if 'y' in x or 'donor' in x or set(sources[rows]) & set(sources[fit]):
        raise ValueError('Targets or overlapping sources in witness inputs')
    donors = np.full(x['z'].shape, -1, int)
    donors[rows] = rows[partners(x['m'][rows], sources[rows])]
    return dict(x, donor=donors)


def exact_pre(z,fit,rows,labels):
    # The write is clipped, but Twin's probability assessor uses the full logit offset.
    z = z.astype(float)
    a = np.c_[np.ones(len(z)),standardize(z.clip(-10,10),fit)]
    return np.column_stack([a[rows]@logit(a[fit],labels[:,j],z[fit,j],180.) for j in range(25)])


def basis(m, z, pre, shift):
    # Pool scarce selected events across labels; shrink label-specific adjustments.
    n = len(m)
    label = np.broadcast_to(np.eye(21)[None], (n,21,21))
    common = np.stack((np.full_like(m,4.), m.clip(-2,2), z.clip(-4,4),
                       (m>=0).astype(float), pre, shift, shift*(m>=0)), -1)
    return np.concatenate((common[:,4:],label),-1)


def calibrator(x, labels, groups):
    """Each label used for this veto comes from a source unseen by its proposer."""
    n = len(groups)
    if labels.dtype!=bool or labels.shape!=(n,25) or any(len(v)!=n for v in x.values()):
        raise ValueError('Calibration requires fit rows only')
    selected = np.zeros_like(labels)
    pre, shift = np.zeros(labels.shape), np.zeros(labels.shape)
    folds = np.full(n,-1)
    for k,(fit,rows) in enumerate(GroupKFold(5).split(groups, groups=groups)):
        parts = propose(inputs(x,rows,fit,groups),fit,rows,labels[fit],groups)
        selected[rows], _ = request(parts['live']['value'])
        pre[rows],shift[rows] = exact_pre(x['z'],fit,rows,labels[fit]),parts['live']['delta']
        np.testing.assert_allclose(pre[rows].clip(-1.5,1.5),parts['pre']['delta'],atol=1.e-10)
        folds[rows] = k
    if (folds<0).any() or (selected[:,4:].sum(1)>1).any():
        raise ValueError('Incomplete or non-exclusive nominations')
    z,m = x['z'],x['m']
    offered = selected[:,4:]
    design = basis(m,z,pre,shift)[offered]
    target = labels[:,4:][offered]
    offset = (z+pre+shift)[:,4:][offered]
    if min(target.sum(), (~target).sum())<10:
        raise ValueError('Insufficient selected positive or negative training examples')
    # Offset retains the original residual as a prior; intercept is lightly penalized.
    beta = logit(design,target,offset,12.)
    f, den = ref(labels,m>=0)
    overall = 2*(labels[:,4:] & (m[:,4:]>=0)).sum()/max(1.,den[4:].sum())
    return dict(beta=beta, f=f[4:], overall=overall, count=len(target), positives=int(target.sum()),
                folds=np.bincount(folds), proposed=offered.sum(0))


def authorize(model, m, z, pre, shift, grant):
    if grant.dtype!=bool or (grant[:,4:].sum(1)>1).any() or (grant[:,:4].sum(1)>1).any():
        raise ValueError('Invalid selected grants')
    old = m[:,4:]>=0
    def risk(d):
        return sigmoid((z+pre+d)[:,4:]+basis(m,z,pre,d)@model['beta'])
    post, prior = risk(shift),risk(np.zeros_like(shift))
    # A positive addition must clear both the macro and overall break-even rates.
    border = .5*np.where(old,np.minimum(model['f'],model['overall']),np.maximum(model['f'],model['overall']))
    def valuable(p):
        return np.where(old,p<border,p>border)
    accepted = valuable(post)
    needed = accepted & ~valuable(prior)
    def veto(allow):
        change = grant.copy()
        change[:,4:] &= allow
        return change
    return dict(post=veto(accepted), decisive=veto(needed), prior_veto=veto(valuable(prior))), post, prior, border


def assign(x, labels, groups, n):
    if not 0<n<len(groups) or labels.shape!=(n,25) or 'y' in x:
        raise ValueError('Only training targets may be passed')
    model = calibrator({k:v[:n] for k,v in x.items()}, labels, groups[:n])
    fit, rows = np.arange(n),np.arange(n,len(groups))
    parts = propose(inputs(x,rows,fit,groups),fit,rows,labels,groups)
    m,z = x['m'][rows],x['z'][rows]
    pre = exact_pre(x['z'],fit,rows,labels)
    np.testing.assert_allclose(pre.clip(-1.5,1.5),parts['pre']['delta'],atol=1.e-10)
    out, audit = {}, {}
    for key, rec in parts.items():
        grant, select = request(rec['value'])
        out[key] = grant
        if key=='pre':
            continue
        controls, p, q, boundary = authorize(model,m,z,pre,rec['delta'],grant)
        for kind, change in controls.items():
            if not np.array_equal(change[:,:4],grant[:,:4]) or (change & ~grant).any():
                raise AssertionError('A veto created an edit')
            out[kind+'_'+key] = change
        if key=='live':
            audit = dict(p=p,q=q,raw_risk=sigmoid(z+pre+rec['delta'])[:,4:],boundary=boundary,
                         delta=rec['delta'],asked=select[0],active=select[2],
                         pre=pre,raw_grant=grant)
    for k,b in out.items():
        if (b[:,4:].sum(1)>1).any() or (b[:,:4].sum(1)>1).any() or ('null' in k and b.any()):
            raise ValueError('Budget exceeded or null update')
    return model,out,audit
