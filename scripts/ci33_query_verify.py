"""Recompute each address-control intervention, pairing by filename before evaluating."""
import argparse
import json
from pathlib import Path
import numpy as np
import ci30_predicate as dec
import ci30_audit as audit
import ci33_axis as axis
from ci33_full_verify import check_inputs, count, decode, digest, read, RUN, ID
from ci33_verify import score


def verify(data,run):
    check=audit.require;full=data/RUN;root=data/run
    m,y,g,names,seen,base,joint=check_inputs(data,full);tau=np.asarray(m['tau'])
    parent=read(full/'verified.json');e=read(root/'COMPLETE.json');m2=read(root/'manifest.json')
    check(e['identity']==m2['identity']==digest({k:v for k,v in m2.items() if k!='identity'}) and e['exact'] and
          e['n']==4572 and m2['parent']==ID and parent['weights']==m2['weights'] and parent['epoch']==m2['epoch'] and
          not m2['independent_test'] and m2['models']==1,'Wrong parent')
    check(audit.sha(root/'probe.npz')==e['files']['probe.npz'] and not list(root.glob('*.part')) and
          all(audit.sha(Path(__file__).parent/k)==sha for k,sha in m2['source'].items()),'Artifact integrity')
    last=[json.loads(b) for b in (root/'events.jsonl').read_bytes().splitlines() if b'stdout_lost' not in b][-1]
    check(last['event']=='complete' and last['n']==4572 and last['scores']==e['scores'],'Journal')
    with np.load(full/'replay.npz',allow_pickle=False) as r,np.load(root/'probe.npz',allow_pickle=False) as a:
        live,_,spec=decode(r,m,y,names)
        for k,j in [('native','z'),('flip','flip'),('y','y'),('names','names')]:
            np.testing.assert_array_equal(a[k],r[j])
        modes=['static','swap','no_product'];who={};paths={}
        for k in modes:
            path=a[k+'_path'];v=a[k+'_action']
            check(v.shape==(4572,2,4) and path.shape==(4572,2,4,2) and np.isfinite(path).all() and
                  path.min()>=0 and path.max()<=1.000001,'Budget or path geometry')
            if k=='no_product':check(np.all(path[...,0]==1) and np.all(path[...,1]==0),'Unintended address change')
            z=axis.read(np.c_[v[:,0],r['z'][:,4:]],np.c_[v[:,1],r['flip'][:,4:]],spec)
            np.testing.assert_allclose(z,axis.read(np.c_[v[:,0],a['native'][:,4:]],np.c_[v[:,1],a['flip'][:,4:]],spec),atol=1.e-12)
            check(count(y,z>=dec.logit(tau))==e['scores'][k],'Output mismatch')
            paths[k]=dict(common_selected=float(path[...,0].mean(dtype=float)),attention_tv=float(path[...,1].mean(dtype=float)),
                          changed=int(np.count_nonzero(path[...,0]<1)),total=int(path[...,0].size),
                          per_label_native=path[:,0].mean(0,dtype=float).tolist())
            who[k]=z
    report={}
    for k,z in who.items():
        result=score(z,dict(active=live),y,g,tau);s=result['scores']['active']
        delta=np.subtract(parent['f1'],result['baseline']['f1'])
        report[k]=dict(control=result['baseline']['f1'],delta=delta.tolist(),interval=s['delta_ci'],
                       corrected=s['corrected'],harmed=s['harmed'],equal_tp=s['equal_tp'],path=paths[k],
                       source_delta={key:np.subtract(count(y[ix],live[ix]>=dec.logit(tau)),count(y[ix],z[ix]>=dec.logit(tau))).tolist()
                                     for key,ix in [('seen',seen),('unseen',~seen)]})
        print(k,np.round(delta,7),s['corrected'],s['harmed'],s['equal_tp'],s['delta_ci'][0],paths[k]['common_selected'])
    audit.save(root/'verified.json',dict(identity=e['identity'],weights=m2['weights'],epoch=m2['epoch'],independent_test=False,
               active=parent['f1'],n=len(y),bits=y.size,groups=len(set(g)),contrasts=report,code=audit.sha(Path(__file__))))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--run',default='ci29_ci33address01')
    verify(**vars(p.parse_args()))
