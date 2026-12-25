"""A pilot-fitted difference of nested logistic predictors. No labels at inference."""
import numpy as np


def sigmoid(z):
    x=np.asarray(z,dtype=np.float64).clip(-80.,80.)
    return 1./(1.+np.exp(-x))


def proposal(a,r,coefficients):
    a=np.asarray(a,dtype=np.float64)
    r=np.asarray(r,dtype=np.float64)
    if not (a.shape==(len(a),4) and r.shape==(len(a),21) and np.isfinite(a).all() and np.isfinite(r).all()):
        raise ValueError('Invalid action or predicted reason scores')
    result={}
    for k in ('global','reason'):
        cols=[]
        for j,w in enumerate(coefficients[k]):
            x=np.delete(a,j,axis=1)
            if k=='reason':
                x=np.column_stack((x,sigmoid(r)))
            sd=np.asarray(w['sd'],float)
            if sd.shape!=(x.shape[1],) or not (sd>0).all() or len(w['beta'])!=len(sd)+2:
                raise ValueError('Invalid conditional head')
            extra=((x-np.asarray(w['mu']))/sd).clip(-6.,6.)
            design=np.column_stack((np.ones(len(a)),a[:,j],extra))
            cols.append(design@np.array(w['beta']))
        z=np.stack(cols,1)
        if z.shape!=a.shape or not np.isfinite(z).all():
            raise ValueError('Incomplete correction')
        result[k]=z
    return a+(result['reason']-result['global'])


def forward(z,flip,coefficients):
    if z.shape!=(len(z),25) or flip.shape!=(len(z),4):
        raise ValueError('Bad view pairing')
    a=.75*z[:,:4].astype(float)+.25*flip[:,[0,1,3,2]].astype(float)
    return np.column_stack((proposal(a,z[:,4:],coefficients),z[:,4:].astype(float)))
