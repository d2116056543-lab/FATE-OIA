"""Estimate a paired-view reason update in the tangent of the deployed role constraint."""
import numpy as np
import ci30_predicate as dec


PARENT='fa061bcf33ecb0fc8196ef63212abc9e2d0fffa653167a4fc949cc282e6a4bfc'
CHECKPOINT='a8dec67ba277d5d478c9a6da8e6f2fc5f6e405d3726eb71a728b644e6c6b284b'
PRED='5bb7699c3cb2ed2e356f0042cfe686d2866c7a386b9cdb26e40849254e3289d5'
ARMS=('original','write','direction')
OWNER=np.array([0,1,2,0,1,2,3,4,5,3,4,5])
PLAN=dict(arms=list(ARMS),parent=PARENT,fit=11646,mirror=.25,reg=.01,clip=1.5,
          primary='direction/tangent',controls=['off','transfer','refit','shuffled'],
          cache=False,uses_test=False,iterations=1,features='two centered within-address log moments',
          criterion='Both splits: reason macro and fixed-volume TP above off, transfer, refit and shuffled; '
                    'no action or longitudinal change; outer prefix p<.05 vs refit. Not a full promotion.')


def tangent(v,w):
    # Delta is shared by aligned native and reflected logits, not added after probability mixing.
    a=dec.sigmoid(v[:,0,13:].astype(float));b=dec.sigmoid(v[:,1,dec.PI[13:]].astype(float))
    p=.75*a+.25*b
    if not ((p>0)&(p<1)).all():raise ValueError('Saturated reason probabilities')
    gamma=(.75*a*(1.-a)+.25*b*(1.-b))/(p*(1.-p))
    m=-np.log1p(-p);weight=np.abs(w[:,9:].astype(float)).sum(0)
    mass=(m*weight).reshape(-1,4,3).sum(2)
    if not (mass>0).all():raise ValueError('Empty role')
    # Inverse-softplus Jacobian after the group-wise normalization, four 3x3 blocks per image.
    left=(m/p).reshape(-1,4,3)/mass[:,:,None];right=(weight*p*gamma).reshape(-1,4,3)
    jac=np.eye(3)*gamma.reshape(-1,4,3,1)-left[:,:,:,None]*right[:,:,None,:]
    np.testing.assert_allclose(((weight*p).reshape(-1,4,1,3)@jac),0.,atol=1.e-12,rtol=0)
    return jac


def stats(v,x,w,prior,y):
    score=dec.signed_readout(v[:,0],v[:,1],w,prior)[:,13:]
    p=dec.sigmoid(score);curvature=p*(1.-p);err=y[:,13:]-p
    base=np.concatenate((np.ones_like(p)[:,:,None],x),2)
    design=(base[:,:,None,:]*np.eye(6)[OWNER,:,None]).reshape(len(y),12,18)
    jac=tangent(v,w);projected=(jac@design.reshape(-1,4,3,18)).reshape(-1,18)
    def equations(a):
        b=a.reshape(-1,18)
        return np.column_stack(((b.T*curvature.ravel())@b,b.T@err.ravel()))
    return np.stack([equations(design),equations(projected)])


def solve(stats,project):
    u=np.asarray(stats,dtype=float)
    if u.shape!=(2,18,19) or not np.isfinite(u).all():raise ValueError('Normal equations')
    np.testing.assert_allclose(u[:,:,:18],u[:,:,:18].transpose(0,2,1),rtol=1.e-12,atol=1.e-10)
    block=u[0].reshape(6,3,19);mean=np.stack([block[k,0,k*3+1:k*3+3]/block[k,0,k*3] for k in range(6)])
    basis=np.zeros((18,12))
    for k in range(6):basis[3*k:3*k+3,2*k:2*k+2]=np.vstack([-mean[k],np.eye(2)])
    eq=basis.T@u[int(project)];a=eq[:,:18]@basis
    ridge=PLAN['reg']*np.diag(a).reshape(6,2).sum(1)
    if not (ridge>0).all():raise ValueError('Degenerate role curvature')
    coef=np.linalg.solve(a+np.diag(np.repeat(ridge,2)),eq[:,18]).reshape(6,2)
    return mean[OWNER],coef[OWNER]


def proposed(x,pars,shuffle=False):
    mean,coef=pars
    change=((x-mean)*coef).sum(2).clip(-PLAN['clip'],PLAN['clip'])
    if shuffle:change=np.roll(change.reshape(-1,4,3),1,axis=2).reshape(-1,12)
    return change
