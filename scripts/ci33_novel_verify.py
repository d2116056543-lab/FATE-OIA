"""Recount same-head novelty controls and a protected nine-reason readout."""
import argparse
import json
from pathlib import Path

import numpy as np

import ci30_audit as audit
from ci30_predicate import sigmoid
import ci33_conditional as cond
from ci33_identify import interval, rates
from ci33_verify import score


def verify(data):
    path=data/'ci29_ci33novel01'
    axis=data/'ci33_axis01'
    read=lambda p:json.loads(p.read_bytes())
    m,e=[read(path/k) for k in ('manifest.json','COMPLETE.json')]
    keys=['live','roll','opposite','inverted','constant','no_xt','no_ref','gate_only','address_only']
    audit.require(m['arms']==keys and m['primary']=='live' and m['identity']==e['identity'] and
                  m['mode']=='pilot' and m['fit']==11646 and m['eval']==e['n']==3124 and e['exact'] and
                  not m['training'] and not m['feature_cache'] and m['mirror']==.25 and
                  m['interpolate']==[.20,.15], 'Unexpected protocol')
    audit.require(all(audit.sha(path/f)==s for f,s in e['files'].items()) and
                  all(audit.sha(Path(__file__).parent/f)==s for f,s in m['scripts'].items()) and
                  not list(path.glob('*.part')), 'Source or output mismatch')
    x,meta,y,g,n=cond.load(data,'outer'); obs=cond.observe(x,meta); tau=np.array(meta['tau'])
    audit.require(all(m[k]==meta[k] for k in ['prior','edges','parent','tau']), 'Parent mismatch')
    audit.require(audit.sha(axis/'pred.npz')==read(axis/'report.json')['replay']['sha'],'Axis archive')
    with np.load(axis/'pred.npz',allow_pickle=False) as a:
        audit.require(np.array_equal(a['names'],n) and np.array_equal(a['y'],y) and np.array_equal(a['tau'],tau),'Axis cohort')
        z=a['z']
    keep=np.r_[0:4,13:25]
    np.testing.assert_allclose(z[:,keep],obs['q'][:,keep],rtol=0,atol=2.e-14)
    np.testing.assert_array_equal(sigmoid(z[:,keep])>=tau[keep],sigmoid(obs['q'][:,keep])>=tau[keep])
    with np.load(path/'actions.npz',allow_pickle=False) as a:
        audit.require(np.array_equal(a['names'],n) and np.array_equal(a['tau'],tau),'Novelty cohort')
        v=a['a']
    audit.require(v.shape==(len(n),len(keys),4) and np.isfinite(v).all(),'Malformed logits')
    candidates={k:np.c_[v[:,i],z[:,4:]] for i,k in enumerate(keys)}
    report=score(z,candidates,y,g,tau)
    np.testing.assert_allclose([report['scores'][k]['f1'][0] for k in keys],e['act'],rtol=0,atol=1.e-14)
    terms={k:q[:,2:4]-z[:,2:4] for k,q in candidates.items()}; margin=obs['margin'][:,2:4]
    report.update(n=len(n),groups=len(set(g)),parent=m['parent'],source=m['identity'],
                  near=rates(margin,terms,y,g),near_ci=interval(margin,y,g,terms),
                  original=read(axis/'sensitivity.json')['baseline']['f1'],bits=len(keys)*y.size,
                  independent_test=False)
    for k,s in report['scores'].items():
        audit.require(s['corrected'][1]==s['harmed'][1]==0 and s['f1'][2:]==report['baseline']['f1'][2:],'Reasons changed')
        print(k,np.round(s['f1'],6),s['corrected'][0],s['harmed'][0],s['equal_tp'][0],
              report['near']['all']['features'][k],np.round(s['delta_ci'][0],6))
    s=report['scores']['live']
    report['promote']=bool(s['delta_ci'][0][0]>0 and s['equal_tp'][0]>0 and
                           all(s['f1'][0]>report['scores'][k]['f1'][0] for k in ('roll','opposite','inverted')))
    audit.save(path/'verified.json',report)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True,type=Path)
    verify(p.parse_args().data)
