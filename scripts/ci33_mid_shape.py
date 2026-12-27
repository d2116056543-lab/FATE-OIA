"""Do the shapes of the six supports add action information at matched score levels?"""
import argparse
from pathlib import Path
import numpy as np
from ci33_mid_did import load, check, audit, digest, estimate, evaluate, PLAN, read, dec


def oriented(a):return np.concatenate((a,a[:,::-1]),axis=2)


def descriptor(t,m,s,z,q,arm=0):
    def side(x):return x.reshape(len(x),2,-1)
    old=np.concatenate((np.repeat(z[:,None,:2],2,1),oriented(z[:,2:4,None]),
                        np.repeat(q[:,None,4:13],2,1),oriented(side(q[:,13:19])),oriented(side(q[:,19:25]))),axis=2)
    x=s[:,arm].reshape(len(t),2,3,9)
    level=np.concatenate([old,oriented(side(t[:,arm])),oriented(side(m[:,arm]))],axis=2)
    # Channel-aligned centroid and dispersion. No fixed region or hand-picked object type.
    loc=x[...,2:6];conf=x[..., [1,6,7,8]]
    return np.concatenate([level,side(loc),side(conf)],axis=2)


def matrix(x,u,tr,mode):
    check(x.shape[2]==61,'Feature contract');level=x[:,:,:37];value=x[:,:,37:]
    if mode=='positions':value=value[:,:,:12]
    if mode=='quality':value=value[:,:,12:]
    def std(v):
        rows=v[tr].reshape(-1,v.shape[-1]);return ((v-rows.mean(0))/np.maximum(1.e-5,rows.std(0))).clip(-5,5)
    if mode=='old_only':return std(level[:,:,25:])
    h=std(level);v=std(value);a=h[tr].reshape(-1,h.shape[-1]);b=v[tr].reshape(-1,v.shape[-1])
    residual=v-h@np.linalg.solve(a.T@a+24.*np.eye(a.shape[1]),a.T@b)
    return std(residual)


def run(data,mid,root):
    t,m,s,z,q,u,y,g,folds,tau,dis=load(data,mid,root);out={};records={}
    for name in ['shape','sham','permuted','positions','quality','old_only','bin_perm']:
        arm={'sham':1,'permuted':2}.get(name,0);x=descriptor(t,m,s,z,q,arm);v=z.copy()
        v[:,2:4],records[name]=estimate(x,u,z[:,2:4],y[:,2:4],g,folds,name,transform=matrix);out[name]=v
    res=evaluate(z,out,y,g,tau,dis,u,'shape',['sham','permuted','old_only','bin_perm'])
    res.update(plan=dict(PLAN,primary='shape',controls=list(out)[1:]),records=records,code=audit.sha(Path(__file__)),
               engine=audit.sha(Path(__file__).with_name('ci33_mid_did.py')),source=audit.sha(root/'COMPLETE.json'),
               fold=digest(folds.tolist()),n=len(y),prefixes=len(set(g)),scope='Training-only geometry probe, not full model F1.')
    audit.save(root/'shape.json',res)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for arg in ('data','mid','root'):ap.add_argument('--'+arg,type=Path,required=True)
    run(**vars(ap.parse_args()))
