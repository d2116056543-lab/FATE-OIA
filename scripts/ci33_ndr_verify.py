"""Audit stored continuous-window observations independently of the GPU collector."""
import argparse
from pathlib import Path
import numpy as np
from ci33_fovea_verify import b,offset,validate,loadpart,summarize


ID='752d7c2a3e7fe542b47eff6fac822d72b64012c1d25f90ce4a227fba41fa4697'
ARMS=['native','shadow','fixed','misplaced','action','difference','bypass']
KEYS=['names','y','views','box','geometry','update','delta']


def windows(box,geo,n):
    b.check(box.shape==(n,2,4,2) and box.dtype==np.uint8 and box[...,0].max()<=30 and box[...,1].max()<=50
            and geo.shape==(n,2,3,2) and np.isfinite(geo).all() and geo[...,0].min()>=0
            and abs(geo[...,1]).max()<1.0001,'Window dimensions or values')
    x,f=box.astype(int).transpose(1,0,2,3)
    np.testing.assert_array_equal(x[:,:,0],f[:,:,0]);np.testing.assert_array_equal(x[:,:,1],50-f[:,:,1])
    np.testing.assert_array_equal(x[:,1],np.broadcast_to([12,25],(n,2)))
    np.testing.assert_array_equal(x[:,0,0],x[:,2,0]);np.testing.assert_array_equal(x[:,2,1],50*(x[:,0,1]<25))
    b.check((abs(x[:,2,1]-x[:,0,1])>=25).all(),'Insufficient displacement')
    delta=abs(x[:,0:1]-x);intersection=np.maximum(0,np.array([15,30])-delta).prod(2)
    return dict(geometry=geo.astype(float).mean((0,1)).tolist(),mean_box=x[:,0].mean(0).tolist(),
                changed_vs_action=int((delta[:,3]>0).any(1).sum()),unique_boxes=len(np.unique(x[:,0],axis=0)),
                overlap=(intersection/450.).mean(0).tolist(),iou=(intersection/(900.-intersection)).mean(0).tolist())


def scores(v,delta,update,spec):
    # Correct action and longitudinal logits before simultaneous messaging. The proposed lateral
    # scores (old BPE + new proposal) redistribute evidence within, never between, signed groups.
    out={};pi=b.dec.PI[:13]
    for k,u in [('mass',np.zeros((len(v),25))),*zip(ARMS,update.transpose(1,0,2))]:
        t=v.astype(float);u=u.clip(-1.5,1.5);t[:,0,:13]+=u[:,:13];t[:,1,:13]+=u[:,pi]
        corr=offset(v,spec,(delta+u[:,13:]).clip(-1.5,1.5));a=b.axis.read(t[:,0],t[:,1],spec)
        a[:,13:]+=corr;out[k]=a
        np.testing.assert_allclose(a[:,2:4]-out['mass'][:,2:4],u[:,2:4],atol=2.e-12,rtol=0)
    return out


def screen(s,tests,outer):
    a=s['native'];base=s['mass'];u,v=a['equal_tp']
    gates=dict(action=a['f1'][0]>base['f1'][0],reason=a['f1'][2]>base['f1'][2],quota=u>=4 and v>=0,
               controls=all(tests[k]['tp']>0 for k in ('action','misplaced','fixed','shadow')))
    if outer:gates.update(prefix=tests['mass']['p']<.05)
    return gates


def verify(data,root):
    m=validate(data,root,ID,ARMS);parts={};sources=[]
    with np.load(root/'pred.npz',allow_pickle=False) as f,np.load(root.parent/'ci29_ci33steer01/pred.npz',allow_pickle=False) as ref:
        b.check(set(f.files)=={part+'_'+k for part in ('cal','outer') for k in KEYS},'Archive schema')
        for part in ('outer','cal'):
            d={k:f[part+'_'+k] for k in KEYS};y,g,tau=loadpart(data,part,d,m['spec'],ref);sources.append(set(g))
            diag=windows(d['box'],d['geometry'],len(y));u=d['update']
            b.check(u.shape==(len(y),len(ARMS),25) and np.isfinite(u).all(),'Scalar update')
            z=scores(d['views'],d['delta'],u,m['spec']);r=summarize(z,y,g,tau,'native')
            r.update(windows=diag,gates=screen(r['scores'],r['contrasts'],part=='outer'));parts[part]=r
    b.check(not sources[0]&sources[1],'Prefix overlap');gates={k:all(p['gates'].values()) for k,p in parts.items()}
    bypass=all(p['scores']['bypass']['equal_tp'][0]>2 and p['scores']['bypass']['equal_tp'][1]>0 for p in parts.values())
    return dict(n=3124,identity=ID,parts=parts,gates=gates,passes_numeric=all(gates.values()),bypass_signal=bypass,
                independent_test=False,verifier=b.audit.sha(Path(__file__)),receipt=b.audit.sha(root/'COMPLETE.json'),
                scope='The numeric gate alone cannot promote a model. Both parts also require positive net fixes '
                      'on triple-agreement positions. See the separate source-aligned common ledger.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--root',type=Path,required=True)
    a=p.parse_args();b.audit.save(a.root/'verified.json',verify(a.data,a.root))
