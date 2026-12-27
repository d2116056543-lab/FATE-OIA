"""Hold true action fixed for reason diagnostics; intervene on terminal messages only."""
import argparse
from pathlib import Path
import numpy as np
from ci33_readout_audit import load, read, audit, check, dec, ap, mix, bootstrap, fixed_volume
from ci33_ground_verify import OWNER
from ci33_comoment_verify import compare


def run(data):
    root=data/'ci33_ground01'; a=load(data,root,'outer'); meta=read(root/'manifest.json')
    with np.load(root/'outer.npz',allow_pickle=False) as f:
        np.testing.assert_array_equal(a['names'],f['names']);raw=f['views'].astype(float);field=f['field'].astype(float)
    y=a['y']; g=a['group']; z=a['live']; cut=dec.logit(a['tau']); x=mix(field); v=mix(raw)
    # Restrict the AP population to the action for which a positive reason is meant to be relevant.
    eligible=y[:,OWNER[:]]==np.array([True]*15+[False]*6)
    summaries={}
    for name,j in [('long',range(4,13)),('support',range(13,19)),('restriction',range(19,25))]:
        rows=[]
        for k in j:
            mask=eligible[:,k-4];t=y[mask,k];ref=(z[mask,k]>=cut[k])[:,None]
            def metrics(p):
                r=p[mask,k];return dict(ap=ap(t,r),tp=int((fixed_volume(r[:,None],ref)[:,0]&t).sum()))
            rows.append(dict(label=k,n=int(mask.sum()),use=int(t.sum()),excluded=int(y[~mask,k].sum()),
                             quota=int(ref.sum()),coarse=metrics(x),sum=metrics(v)))
        summaries[name]=dict(rows=rows,ap=[float(np.mean([r[u]['ap'] for r in rows])) for u in ['coarse','sum']],
            tp=[sum(r[u]['tp'] for r in rows) for u in ['coarse','sum']])
    spec=meta['spec']; arms={}
    for k,subset in [('coarse_all',slice(4,25)),('coarse_front',slice(4,13)),('coarse_support',slice(13,19)),
                     ('coarse_restriction',slice(19,25)),('coarse_side',slice(13,25)),('replay',slice(0,0))]:
        a0=raw.copy();a0[:,:,subset]=field[:,:,subset]
        z0=dec.signed_readout(a0[:,0],a0[:,1],spec['edges'],spec['prior'])
        u=z.copy();u[:,:4]=z0[:,:4];arms[k]=u
    np.testing.assert_array_equal(arms['replay'],z)
    np.testing.assert_allclose(arms['coarse_all']-z,(arms['coarse_side']-z)+(arms['coarse_front']-z),atol=1.e-12)
    np.testing.assert_allclose(arms['coarse_side']-z,(arms['coarse_support']-z)+(arms['coarse_restriction']-z),atol=1.e-12)
    table=compare(z,arms,y,g,a['tau'],'replay')
    return dict(n=len(y), summaries=summaries, messages=table, source=audit.sha(root/'outer.npz'),
                scope='Ground truth for evaluation strata only. Replace only terminal reason-to-action inputs; '
                      'earlier queries, action logits and output reasons stay fixed. No assertion of spatial or real-world causality.')


if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('--data',type=Path,required=True);d=arg.parse_args().data
    r=run(d);audit.save(d/'ci33_ground01'/'readout_path.json',r)
    for k,v in r['summaries'].items():print(k,v['ap'],v['tp'])
    for k,v in r['messages'].items():print(k,v['f1'][0],v['equal_tp'][0],v['silent_tp'],v['marked_tp'])
