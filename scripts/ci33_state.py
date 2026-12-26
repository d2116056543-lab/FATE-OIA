"""State transport of same-frame signed predicate messages, without fitted correction slopes."""
import argparse
import json
from pathlib import Path
import numpy as np
import ci30_audit as audit
import ci30_predicate as layer
import ci33_conditional as cond
import ci33_axis as axis
from ci33_transport import coverage,subsets


def indirect(energy,delta):
    states=audit.STATES
    z=layer.marginal(energy,states)
    adjusted=layer.marginal(energy+delta@states.T,states)
    return adjusted-z-delta


def carry(z,flip,e,f,spec):
    final=axis.read(z,flip,spec)
    raw=layer.signed_readout(z,flip,spec['edges'],spec['prior'],mode='mirror_only')
    d=final[:,:4]-raw[:,:4];pi=layer.PI[:4]
    for q,u in [(z,e),(flip,f)]:
        audit.require(np.max(np.abs(q[:,:4]-layer.marginal(u,audit.STATES)))<1.e-5,'State identity')
    def move(change):
        return .75*indirect(e,change)+.25*indirect(f,change[:,pi])[:,pi]
    def amend(v):
        out=final.copy();out[:,:4]+=v;return out
    a=move(d);b=move(d*np.array([1.,1.,0.,0.]));c=move(d*np.array([0.,0.,1.,1.]))
    wrong=layer.signed_readout(z,flip,spec['edges'],spec['prior'],mode='wrong_side')
    # Each action's direct message is already present; never add it twice.
    control=move(wrong[:,:4]-raw[:,:4]);stop=np.zeros_like(d);stop[:,1]=d[:,1]
    np.testing.assert_allclose(move(stop)[:,1],0.,rtol=0.,atol=1.e-12)
    np.testing.assert_allclose(indirect(raw[:,:4]@audit.STATES.T,d),0.,rtol=0.,atol=1.e-12)
    rows=dict(axis=final,all_paths=amend(a),long_to_turn=amend(np.c_[np.zeros_like(b[:,:2]),b[:,2:]]),
              within_axis=amend(np.c_[b[:,:2],c[:,2:]]),wrong_side=amend(control),reversed=amend(-a))
    return rows


def run(data,root,split):
    x,m,y,g,n=cond.load(data,split);dev=split=='development'
    s=json.loads((data/('ci33_axis_full01' if dev else 'ci33_axis01')/'decoder.json').read_bytes())
    audit.require(s['parent']==m['parent'] and s['tau']==m['tau'],'Protocol mismatch')
    p=data/('ci29_single_full01' if dev else 'ci29_single_pilot02')/(split+'.npz')
    digest=cond.H[split] if dev else 'c4a157a4af4a486c0f3227ed23d989d7e3a182ae3ce121d54c83c7f2cef01294'
    audit.require(audit.sha(p)==digest,'Energy archive changed')
    with np.load(p,allow_pickle=False) as a:
        audit.require(np.array_equal(a['names'],n) and np.array_equal(a['y'],y) and np.array_equal(a['tau'],m['tau'])
                      and all(np.array_equal(a[k],x[k]) for k in ('z','flip')),'Parent alignment')
        arg=[a[k].astype(float) for k in ('z','flip','energy','flip_energy')]
    d=cond.observe(x,m);rows=dict(baseline=d['q'],**carry(*arg,s));tau=np.array(m['tau'])
    test=carry(*(a[[123]] for a in arg),s)
    for k,v in test.items():
        np.testing.assert_allclose(rows[k][[123]],v,rtol=0.,atol=1.e-12)
        np.testing.assert_array_equal(rows[k][:,4:],rows['axis'][:,4:])
    scores=cond.table(rows,d,y,g,tau,4000)
    extra=subsets(rows,y,g,tau,coverage(data,n,g)) if dev else {}
    root.mkdir(exist_ok=False,parents=True)
    audit.save(root/'report.json',dict(primary='all_paths',n=len(n),split=split,source=digest,
               code=audit.sha(Path(__file__)),scores=scores,subsets=extra,independent_test=False))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--split',choices=['outer','development'],required=True);run(**vars(ap.parse_args()))
