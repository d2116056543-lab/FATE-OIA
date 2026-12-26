"""Separate parent-dependent covariates from residual slope transport on matched training images."""
import argparse
import json
from pathlib import Path
import numpy as np
import ci30_audit as audit
import ci30_predicate as layer
import ci33_conditional as cond


def trainref(data):
    x,m,y,g,n=cond.load(data,'cal')
    ref=data/'ci29_single_full01'
    meta=json.loads((ref/'manifest.json').read_bytes())
    path=ref/'trainref.npz'
    audit.require(audit.sha(path)=='787b72992399950288b4fc978f13a894a049fc63c5cd01f3c7a1d3734801537b','Reference hash')
    with np.load(path,allow_pickle=False) as f:
        audit.require('y' not in f and np.array_equal(n,f['names']) and np.array_equal(g,f['group']) and
                      np.array_equal(f['tau'],meta['tau']) and meta['tau']==m['tau'],'Not the same images')
        raw={k:f[k].astype(float) for k in cond.OBS}
    return raw,meta,y,g,n


def coverage(data,n,g):
    path=data/'ci27_scan01/data.json'
    audit.require(audit.sha(path)=='30576686c809d0488244fc880adbe9131246749b2952144c14424d29cbd86b64','Population changed')
    train=json.loads(path.read_bytes())['names']
    seen=np.isin(g,[Path(x).stem.split('_')[0] for x in train])
    audit.require(not set(n)&set(train) and len(train)==16082 and seen.sum()==3161 and (~seen).sum()==1411,'Overlap')
    return seen


def subsets(rows,y,g,tau,seen):
    out={}
    for key,ix in [('shared_prefix',seen),('unseen_prefix',~seen)]:
        b=layer.sigmoid(rows['baseline'][ix])>=tau
        out[key]=dict(n=int(ix.sum()),groups=len(set(g[ix])),scores={})
        for k,z in rows.items():
            p=layer.sigmoid(z[ix]);r=audit.evaluate(y[ix],p>=tau,p,b)
            out[key]['scores'][k]={j:r[j] for j in ('f1','mAP','equal_tp','corrected','harmed')}
    return out


def transport(a,b,weak,strong):
    # Keep the fitted discriminant and change only which parent supplies the unlabelled residual projection.
    result={**a,'groups':[]}; drift=[]
    for left,right in zip(a['groups'],b['groups']):
        merged={**left,'params':right['params']};result['groups'].append(merged)
        u,v=np.asarray(left['beta']),np.asarray(right['beta'])
        drift.append(dict(indices=list(left['params']),cosine=float(u@v/max(1.e-12,np.linalg.norm(u)*np.linalg.norm(v))),
                          first_mass=left['mass'],second_mass=right['mass']))
    return result,dict(slope=drift,score_shift=(strong['q']-weak['q']).mean(0).tolist(),
                       rms=np.sqrt(((strong['q']-weak['q'])**2).mean(0)).tolist())


def run(data,root):
    a,ma,y,g,n=cond.load(data,'cal'); b,mb,_,_,_=trainref(data)
    weak=cond.observe(a,ma); strong=cond.observe(b,mb)
    old=cond.fit(a,ma,y,g,'joint'); new=cond.fit(b,mb,y,g,'joint')
    mapped,shift=transport(old,new,weak,strong)
    models=dict(weak=old,projection=mapped,same_parent=new,logic=cond.fit(b,mb,y,g,'logic'),
                views=cond.fit(b,mb,y,g,'views'),shuffled=cond.fit(b,mb,y,g,'shuffled'))
    root.mkdir(parents=True,exist_ok=True);audit.save(root/'weights.json',models)
    x,m,t,g2,n2=cond.load(data,'development'); audit.require(m==mb and not set(n)&set(n2),'Wrong data')
    obs=cond.observe(x,m);tau=np.asarray(m['tau']);rows={'baseline':obs['q']}
    for k,v in models.items(): rows[k]=cond.infer(x,m,v)
    rows['opposite']=cond.infer(x,m,new,'opposite')
    rows['turns']=cond.infer(x,m,new,'turns')
    same=coverage(data,n2,g2)
    report=cond.table(rows,obs,t,g2,tau,2000)
    checks=subsets(rows,t,g2,tau,same)
    audit.save(root/'report.json',dict(primary='same_parent',weights=audit.sha(root/'weights.json'),
                script=audit.sha(Path(__file__)),fit='1312 in-sample strong parent images, never development labels',
                n=len(t),shift=shift,scores=report,subsets=checks,independent_test=False))
    print('cosines',np.round([v['cosine'] for v in shift['slope']],3))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);ap.add_argument('--root',type=Path,required=True)
    run(**vars(ap.parse_args()))
