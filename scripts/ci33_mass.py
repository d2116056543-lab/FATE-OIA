"""Can within-role reallocation help reasons without weakening the original action evidence?"""
import argparse
from pathlib import Path
import numpy as np
from ci33_bpe_replication import b,source
from ci33_bpe_transfer_verify import restore


def project(before,proposed,edges):
    # KL projection in nonnegative message mass, independently for each sign and side.
    w=np.asarray(edges,float)[:,9:];m=np.abs(w).sum(0)
    b.check(w.shape==(4,12) and np.all(m>0) and np.all((w!=0).sum(0)==1) and
            np.array_equal(np.argmax(abs(w),axis=0),[2]*3+[3]*3+[2]*3+[3]*3) and
            (w[:,:6]>=0).all() and (w[:,6:]<=0).all(),'Invalid edge map')
    a=np.logaddexp(0.,before);t=np.logaddexp(0.,proposed)
    def mass(x):return (x*m).reshape(len(x),4,3).sum(2)
    ratio=mass(a)/mass(t);p=t*np.repeat(ratio,3,axis=1)
    result=p+np.log(-np.expm1(-p))
    b.check(np.isfinite(result).all(),'Nonfinite projection')
    np.testing.assert_allclose(mass(np.logaddexp(0.,result)),mass(a),rtol=1.e-12,atol=1.e-12)
    return result


def readout(v,spec,update):
    b.check(v.shape==(len(update),2,25) and update.shape[1:]==(12,),'Shape')
    def raw(t):return b.dec.signed_readout(t[:,0],t[:,1],spec['edges'],spec['prior'],mode='mirror_only')[:,13:]
    base=b.axis.read(v[:,0],v[:,1],spec)
    u=v.astype(float);u[:,0,13:]+=update.clip(-1.5,1.5);u[:,1,13:]+=update[:,b.dec.PI[13:]-13].clip(-1.5,1.5)
    unconstrained=b.axis.read(u[:,0],u[:,1],spec);a=raw(v);f=raw(u);c=project(a,f,spec['edges'])
    # The graph computes both messages simultaneously. Redistributed reason logits see the old action input.
    delta=(np.logaddexp(0.,c)-np.logaddexp(0.,a))@np.asarray(spec['edges'])[:,9:].T
    np.testing.assert_allclose(delta,0.,atol=2.e-12,rtol=0.)
    z=base.copy();z[:,13:]+=c-a
    private=base.copy();private[:,13:]+=f-a
    np.testing.assert_allclose(private[:,4:],unconstrained[:,4:],atol=2.e-12,rtol=0.)
    return dict(live=base,unconstrained=unconstrained,conserved=z,private=private),float(abs(delta).max())


def evaluate(data,part):
    pilot,params=source(data);full=part=='development';outer=part=='outer'
    root=data/('ci33_bpe_transfer01' if full else 'ci29_ci33bpe01' if outer else 'ci33_bpe_side02')
    receipt=b.read(root/'COMPLETE.json');sha=receipt['files']['pred.npz'] if outer else receipt['sha']
    b.check(b.audit.sha(root/'pred.npz')==sha,'Source')
    spec=b.read(root/'manifest.json')['spec'] if full else pilot['spec']
    _,meta,y,g,names=b.cond.load(data,part);tau=np.asarray(meta['tau']);cut=b.dec.logit(tau)
    np.testing.assert_array_equal(tau,spec['tau'])
    with np.load(root/'pred.npz',allow_pickle=False) as d:
        np.testing.assert_array_equal(d['names'],names);views=d['views']
        if full:delta=restore(d['inside'],d['outside'],params)['side_reason']
        else:delta=d['delta'][:,0,13:].astype(float)
    z,err=readout(views,spec,delta);base=z['live'];old=base>=cut
    anchor=b.read(root/'verified.json' if full else data/'ci33_bpe_side02'/(part+'_verified.json'))
    report=b.score(base,z,y,g,tau,4000)
    for k,t in z.items():
        s=report['scores'][k];bits=t>=cut
        if k in ('live','unconstrained'):
            ref=anchor['scores']['live' if k=='live' else 'side_reason']
            b.check(all(s[u]==ref[u] for u in ('f1','equal_tp','corrected','harmed')),'Previous run drift')
        else:np.testing.assert_array_equal(base[:,:13],t[:,:13])
        s['side_ap']=float(np.mean([b.ap(y[:,j],t[:,j]) for j in range(13,25)]))
        s['by_label']=((b.fixed_volume(t,old)&y).astype(int)-(old&y)).sum(0).tolist()
        print(part,k,s['f1'][::2],s['equal_tp'],s['corrected'],s['harmed'],s['side_ap'],flush=True)
    report.update(n=len(y),message_max=err,source=sha,prefixes=len(set(g)))
    return report


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();parts={k:evaluate(a.data,k) for k in ['outer','cal','development']}
    b.audit.save(a.output,dict(parts=parts,verifier=b.audit.sha(Path(__file__)),independent_test=False,
                 scope='Post hoc: designed after inspecting six development switches. Private is a detached diagnostic, '
                       'not a coupled explanation. Conserved reallocates within each of four signed triplets.'))
