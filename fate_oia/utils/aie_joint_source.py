"""Audit one predeclared evidence link per prefix. No policy selection or model calls."""
import numpy as np


def _table(x, n):
    x=np.asarray(x)
    if (x.shape!=(n,25) or x.dtype.kind!='f' or not np.isfinite(x).all()
            or (x<0).any() or (x>1).any()):
        raise ValueError('Expected an aligned N x 25 probability table')
    return x.astype(float)


def path_effects(live, locked, rerouted):
    """Locked means locking the next instruction, not freezing its score or the readout."""
    if np.ndim(live)!=2 or not len(live):
        raise ValueError('Empty or invalid response table')
    a,b,c=(_table(v,len(live)) for v in (live,locked,rerouted))
    fixed,route,total=a-b,b-c,a-c
    if not np.allclose(fixed+route,total,atol=1.e-14,rtol=0.):
        raise ArithmeticError('Nonconserving response decomposition')
    return dict(fixed=fixed,via_route=route,total=total)


def audit_links(prefix, truth, labels, source, polarity, declared, arms, tolerance=1.e-6):
    """Inputs must be aligned externally; eligibility, source and signs precede interventions.

    `matched` is the result of perturbing an equal-cost control footprint and rerouting.
    The real footprint must outperform that control in removal impact, not just be salient.
    """
    y,idx,owner,direction,used=map(np.asarray,(truth,labels,source,polarity,declared))
    if y.ndim!=2 or not len(y) or y.shape[1]!=25 or y.dtype.kind!='b':
        raise ValueError('Expected binary truth rows')
    n=len(y)
    if len(prefix)!=n or len(set(prefix))!=n or any(not str(p).strip() for p in prefix):
        raise ValueError('Exactly one row per scene prefix')
    if used.shape!=(n,) or used.dtype.kind!='b' or not np.isfinite(tolerance) or tolerance<0:
        raise ValueError('Invalid predeclared eligibility or comparison tolerance')
    if any(x.shape!=(n,2) or x.dtype.kind not in 'iu' for x in (idx,owner,direction)):
        raise ValueError('Each record needs two signed label references')
    ids=idx[used]; signs=direction[used].astype(float)
    if ((ids[:,0]<0).any() or (ids[:,0]>=4).any() or (ids[:,1]<4).any() or (ids[:,1]>=25).any()
            or not np.isin(signs,[-1.,1.]).all()):
        raise ValueError('Not an action-reason pair with predeclared polarity')
    if (owner[used]<0).any() or not np.array_equal(owner[used,0],owner[used,1]):
        raise ValueError('A single claimed link must use the same read identifier')
    needed={'live','matched','wrong_identity','wrong_sign','wrong_content',
            'fixed_replacement','rerouted_replacement'}
    if set(arms)!=needed:
        raise ValueError('Supply all matched intervention arms')
    p={name:_table(x,n) for name,x in arms.items()}
    effects=path_effects(p['live'],p['fixed_replacement'],p['rerouted_replacement'])
    out=dict(total=n,claimed=int(used.sum()),claim_coverage=float(used.mean()),
             joint_all_controls=0,truth_joint_all_controls=0,joint_coverage=0.,
             diagnostic_positive=False,controls={},path={})
    if not used.any():
        return out
    rows=np.nonzero(used)[0][:,None]
    gold=2.*y[rows,ids]-1.
    change={k:p['live']-p[k] for k in ('wrong_identity','wrong_sign','wrong_content')}
    change['matched']=p['matched']-p['rerouted_replacement']
    change['remove']=effects['total']
    for k,x in effects.items():
        out['path'][k]=(x[rows,ids]*signs).mean(0).tolist()
    signed,truthful=[],[]
    for name,x in change.items():
        pair=x[rows,ids]
        a=(pair*signs).min(1)
        b=(pair*gold).min(1)
        signed.append(a);truthful.append(b)
        out['controls'][name]=dict(task_mean=(pair*signs).mean(0).tolist(),min_mean=float(a.mean()),
                                 joint=int((a>tolerance).sum()),truth_joint=int((b>tolerance).sum()))
    weak,quality=np.min(signed,0),np.min(truthful,0)
    def lower(values):
        if len(values)<2:return None
        return float(values.mean()-2.2414027276*values.std(ddof=1)/np.sqrt(len(values)))
    out.update(joint_all_controls=int((weak>tolerance).sum()),
               truth_joint_all_controls=int((quality>tolerance).sum()),
               joint_coverage=float((weak>tolerance).sum()/n),
               joint_both_coverage=float(((weak>tolerance)&(quality>tolerance)).sum()/n),
               signed_lower975=lower(weak),truth_lower975=lower(quality),
               same_link_lower975=lower(np.minimum(weak,quality)))
    out['diagnostic_positive']=bool(len(weak)>1 and out['same_link_lower975']>tolerance)
    return out
