"""Read-only replay of the one-pass predicate feedback controls."""
import argparse
import json
from pathlib import Path
import numpy as np
from ci33_lift_verify import archive, axis, check, dec, digest, read, score, audit, test_delta
from ci33_jec_verify import explain
from ci33_query_factor_verify import paths


ID='503cd3fc398d29e6156608d836355a9e9e005e5e51d6fe524d1ebd58bb1f96bd'
ARMS=['live','peer','wrong','self','all','single','reverse']


def validate_signal(residual,signal):
    check(residual.shape==signal.shape and residual.shape[1:]==(2,21) and np.isfinite(residual).all(),'Signal shape')
    mirror=residual[:,::-1][:,:,dec.SIDE]
    # Minmod by its positive and negative parts, independent of the training-side implementation.
    expected=np.minimum(np.maximum(residual,0.),np.maximum(mirror,0.))+np.maximum(np.minimum(residual,0.),np.minimum(mirror,0.))
    np.testing.assert_array_equal(signal,expected)
    np.testing.assert_array_equal(signal,signal[:,::-1][:,:,dec.SIDE])
    return dict(active=float((signal!=0).mean()),raw_abs=float(abs(residual).mean()),kept_abs=float(abs(signal).mean()))


def eligibility(summary,detail,contrasts):
    s=summary['scores']['peer']
    a,r=s['equal_tp']
    return dict(macros=all(s['f1'][j]>summary['baseline']['f1'][j] for j in (0,2)),
                quota=a>=5 and r>=2,matched=all(contrasts[k]['tp']>=3 and contrasts[k]['p']<.05
                                               for k in ('wrong','self','single')),
                conditional=all(detail['peer'][k]>=detail['live'][k] for k in ('support','restriction')))


def verify(data,root):
    old=archive(data,data/'ci33_lift01','outer')
    meta,end=[read(root/name) for name in ('manifest.json','COMPLETE.json')]
    check(ID==meta['identity']==end['identity']==digest({k:v for k,v in meta.items() if k!='identity'}) and
          meta['plan']['arms']==ARMS and meta['parent']==old['source'] and
          all(audit.sha(Path(__file__).with_name(k))==v for k,v in meta['code'].items()),'Identity')
    check(end['n']==3124 and end['sha']==audit.sha(root/'outputs.npz') and not list(root.glob('*.part')),'Incomplete output')
    events=[json.loads(t) for t in (root/'events.jsonl').read_bytes().splitlines()]
    check(events[0]['identity']==events[-1]['identity']==ID and events[-1]['event']=='complete' and
          [v['n'] for v in events if v['event']=='rgb']==[5,*range(400,3124,400),3124],'Coverage')
    y,g,tau,spec=[old[k] for k in ('y','group','tau','spec')]
    cut=dec.logit(tau)
    views,addr,z,details={},{},{},{}
    with np.load(root/'outputs.npz',allow_pickle=False) as d:
        np.testing.assert_array_equal(d['names'],old['names'])
        np.testing.assert_array_equal(d['live'],old['views']['live'])
        signal=validate_signal(d['residual'],d['consensus'])
        for k in ARMS:
            v=views[k]=d[k].astype(float)
            check(v.shape==(3124,2,25) and np.isfinite(v).all(),'View')
            z[k]=axis.read(v[:,0],v[:,1],spec)
            details[k]=explain(v,y,z[k],cut)
            if k=='live':continue
            addr[k]={}
            for tag,budget,perm in [('aa',96,dec.PI[:4]),('ar',48,dec.SIDE)]:
                a=d[k+'_'+tag]
                check(a.shape==(3124,2,len(perm)) and a.dtype==np.uint8 and a.max()<=budget,'Address budget')
                addr[k][tag]=(.75*a[:,0]+.25*a[:,1,perm]).mean(0).tolist()
    np.testing.assert_array_equal(z['live'],old['live'])
    summary=score(z['live'],z,y,g,tau,4000)
    contrasts={k:test_delta(y,z['peer'],z['live']>=cut,z[k],g) for k in ARMS if k!='peer'}
    gates=eligibility(summary,details,contrasts)
    route=paths(y,cut,views['live'],views['peer'],spec['edges'])
    check([sum(a) for a in zip(*route['restore'].values())]==[summary['scores']['peer'][k][0]
                                                              for k in ('corrected','harmed')],'Path sums')
    summary.update(identity=ID,verifier=audit.sha(Path(__file__)),receipt=audit.sha(root/'COMPLETE.json'),n=len(y),
                   groups=len(set(g)),signal=signal,addresses=addr,conditional=details,contrasts=contrasts,
                   paths=route,gates=gates,eligible=all(gates.values()),
                   scope='Training-side pilot. One additional read with tied weights. No new checkpoint, no test selection.')
    for k,row in summary['scores'].items():print(k,row['f1'][::2],row['equal_tp'])
    print(gates,contrasts)
    return summary


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',type=Path,required=True)
    ap.add_argument('--root',type=Path,required=True)
    args=ap.parse_args()
    audit.save(args.root/'verified.json',verify(args.data,args.root))
