"""Diagnose training-side output drift. Never export a tuned scale or use test labels."""
from pathlib import Path
import argparse
import numpy as np
from ci33_full_verify import RUN, read, check, audit, axis, dec, count
from ci33_verify import decompose


def measure(x,y,d):
    err=dec.sigmoid(x)-y
    def loss(z):return np.logaddexp(0.,np.where(y,-z,z)).mean()
    def analyse(move):
        # Directional derivatives on a chord in output space, NOT the weight-space trajectory.
        diff=lambda t:float(((dec.sigmoid(x+t*move)-y)*move).mean())
        lo=0.;hi=1.
        for _ in range(48):
            mid=(lo+hi)/2
            if diff(mid)<0:lo=mid
            else:hi=mid
        return dict(slope=diff(0.),end_slope=diff(1.),bce_delta=float(loss(x+move)-loss(x)),
                    chord_best_fraction=lo,chord_best_delta=float(loss(x+lo*move)-loss(x)))
    avg=d.mean(0);xc=x-x.mean(0);slope=(d*xc).sum(0)/np.maximum(1.e-14,(xc*xc).sum(0));res=d-avg-xc*slope
    energy=max(1.e-14,float(np.square(d).sum()))
    parts=dict(offset=float(len(x)*np.square(avg).sum()/energy),scale=float(np.square(xc*slope).sum()/energy),
               residual=float(np.square(res).sum()/energy))
    check(abs(sum(parts.values())-1.)<1.e-8,'Inconsistent energy')
    return dict(energy=parts,mean_shift=avg.tolist(),rms=np.sqrt(np.square(d).mean(0)).tolist(),
                slope_per_class=(err*d).mean(0).tolist(),full=analyse(d),centered=analyse(d-avg),residual=analyse(res))


def run(data,root):
    m=read(root/'manifest.json');c=read(root/'train_choice.json');spec=read(data/RUN/'decoder.json');table={}
    d=data/'ci28_scores01';files=read(d/'COMPLETE.json')['files'];labels={}
    for key in ['oof0','oof1','oof2','oof3','outer']:
        path=d/(key+'.npz');check(audit.sha(path)==files[key],'Label reference')
        with np.load(path,allow_pickle=False) as f:labels.update(zip(f['names'],f['y']))
    with np.load(root/'select_partial.npz',allow_pickle=False) as f:
        check(str(f['identity'])==m['identity'] and len(f['names'])==1312,'Invalid selection record')
        y=np.array([labels[k] for k in f['names']],bool);tau=np.asarray(spec['tau']);cut=dec.logit(tau)
        z={k:axis.read(f[k][:,0],f[k][:,1],spec) for k in ('original','level0','level1','level2')}
    ref=z['original'];directions=[]
    for key,v in z.items():
        loss=np.logaddexp(0.,np.where(y,-v,v));np.testing.assert_allclose([loss[:,:4].mean(),loss[:,4:].mean()],c['risk'][key],rtol=0,atol=1.e-12)
        if key=='original':continue
        delta=v-ref;directions.append(delta/np.linalg.norm(delta));r=decompose(ref,v,y,cut)
        actual=np.subtract(count(y,v>=cut),count(y,ref>=cut))[::2]
        np.testing.assert_allclose(np.add(r['rank'],r['rate']),actual,atol=1.e-13,rtol=0)
        prob=decompose(dec.sigmoid(ref),dec.sigmoid(v),y,tau)
        for part in ('rank','rate'):np.testing.assert_allclose(prob[part],r[part],atol=1.e-13,rtol=0)
        table[key]=dict(action=measure(ref[:,:4],y[:,:4],delta[:,:4]),reason=measure(ref[:,4:],y[:,4:],delta[:,4:]),
                        f1=count(y,v>=cut),rank=r['rank'],rate=r['rate'])
        print(key,table[key]['f1'][::2],r['rank'],r['rate'])
        for k in ('action','reason'):
            row=table[key][k];print(k,row['energy'],row['full'],row['residual']['slope'],flush=True)
    gram=np.stack(directions).reshape(3,-1)
    result=dict(n=len(y),identity=m['identity'],base=count(y,ref>=cut),variants=table,cosine=(gram@gram.T).tolist(),
                note='Diagnostic chords and label-assisted counterfactuals, not independent predictions or a new weight step.',
                code=audit.sha(Path(__file__)),source=audit.sha(root/'select_partial.npz'))
    result['supersedes']='train_risk_diagnostic.json: invalid cut units in rank and rate only'
    audit.save(root/'train_risk_checked.json',result)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);ap.add_argument('--root',type=Path,required=True)
    run(**vars(ap.parse_args()))
