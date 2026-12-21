"""A fixed-cut, train-only action acquisition rule. No logits are fitted on test."""
import numpy as np


def bucket(m):
    return np.searchsorted([.25,.75,1.5],abs(m),side='right')+4*(m>=0)


def fit_rule(m,y,change,groups):
    # Fit expected change in macro-F1, not expected posterior movement. Each table
    # row only uses information available before the local content is accessed.
    if (m.ndim!=2 or m.shape[1]!=4 or m.shape!=y.shape or m.shape!=change.shape or
            not np.isin(y,[0,1]).all() or len(m)!=len(groups) or not np.isfinite(m+change).all()):
        raise ValueError('Expected aligned, finite action observations')
    y = y.astype(float)
    before,after = m>=0,m+change>=0
    den = np.maximum(1.,y.sum(0)+before.sum(0))
    f = 2*(before*y).sum(0)/den
    reward = (after.astype(float)-before)*(2*y-f)*len(m)/den
    b = bucket(m)
    if (abs(change)>1.500001).any():
        raise ValueError('Correction exceeds bound')
    values = np.zeros((8,4))
    counts = np.zeros((8,4),dtype=int)
    signs = np.zeros((8,4),dtype=int)
    for i in (0,1,2,4,5,6):
        mask = b==i
        counts[i] = mask.sum(0)
        sums = (reward*mask).sum(0)
        signs[i] = sum(((reward*mask*(groups!=g)[:,None]).sum(0)>0).astype(int) for g in range(5))
        # Shrink small cells, and reject a gain confined to a single fold.
        valid = (counts[i]>=30)&(signs[i]==5)&((mask&(before!=after)).sum(0)>=5)
        values[i] = np.where(valid,np.maximum(sums,0)/(counts[i]+50),0)
    return dict(values=values,counts=counts,positive_leave_one_out=signs)


def select(m,values):
    if m.ndim!=2 or m.shape[1]!=4 or values.shape!=(8,4) or not np.isfinite(values).all():
        raise ValueError('Bad action menu')
    gain = values[bucket(m),np.arange(4)]
    return (np.eye(4,dtype=bool)[gain.argmax(1)] & (gain>0) & (abs(m)<1.5))
