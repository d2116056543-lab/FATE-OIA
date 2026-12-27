"""Post-hoc paired breakdown using the independently acquired frozen/static/coarse references."""
import argparse
from pathlib import Path
import numpy as np
from ci33_lift_verify import archive
import ci33_fovea_verify as fo
from ci33_fovea_verify import b


def counts(y,initial,after,mask):
    flip=(after!=initial)&mask;correct=initial==y
    return dict(n=int(mask.sum()),errors=int((mask&~correct).sum()),corrected=int((flip&~correct).sum()),
                harmed=int((flip&correct).sum()),net=int((flip&~correct).sum()-(flip&correct).sum()))


def decision(report,result,ndr):
    primary='native' if ndr else 'innovation'
    conditions={p:result[p]['ledger'][primary]['common']['net']>0 for p in ('outer','cal')}
    numeric=report['passes_numeric' if ndr else 'eligible']
    # The common-error requirement was preregistered only for the continuous window.
    return dict(primary=primary,numeric=numeric,common_net_positive=conditions,
                eligible=numeric and (not ndr or all(conditions.values())))


def check(data,root,method):
    report=b.read(root/'verified.json');m=b.read(root/'manifest.json');spec=m['spec']
    b.check(report['identity']==m['identity']==method.ID and report['receipt']==b.audit.sha(root/'COMPLETE.json') and
            report['verifier']==b.audit.sha(Path(method.__file__)) and
            b.audit.sha(root/'pred.npz')==b.read(root/'COMPLETE.json')['files']['pred.npz'],'Not verified')
    result={}
    with np.load(root/'pred.npz',allow_pickle=False) as f:
        for part in ('outer','cal'):
            d={k:f[part+'_'+k] for k in method.KEYS};ref=archive(data,data/'ci33_lift01',part)
            np.testing.assert_array_equal(d['names'],ref['names']);np.testing.assert_array_equal(d['y'],ref['y'])
            with np.load(data/'ci33_ground01'/(part+'.npz'),allow_pickle=False) as old:
                np.testing.assert_array_equal(old['names'],d['names']);field=old['field']
            v=ref['views']['live'].copy();v[:,:,:4]=field[:,:,:4];tau=b.dec.logit(spec['tau'])
            coarse=b.axis.read(v[:,0],v[:,1],spec)[:,:4]>=tau[:4];static=ref['z']['static'][:,:4]>=tau[:4]
            z=method.scores(d['views'],d['delta'],d['action' if method is fo else 'update'],spec)
            live=z['mass'][:,:4]>=tau[:4];ref_live=ref['z']['live'][:,:4]>=tau[:4];truth=d['y'][:,:4]
            common=(ref_live==static)&(ref_live==coarse)&(ref_live==live)
            silent=np.stack([~d['y'][:,4:][:,b.OWNER==a].any(1) for a in range(4)],1)
            masks={'all':np.ones_like(common),'common':common,'silent':silent,'common_silent':common&silent,
                   'common_reported':common&~silent,'disagree':~common}
            ledger={}
            for k,t in z.items():
                pred=t>=tau;b.check(b.count(d['y'],pred)==report['parts'][part]['scores'][k]['f1'],'Score changed')
                sums=ledger[k]={j:counts(truth,live,pred[:,:4],s) for j,s in masks.items()}
                b.check(sums['all']['net']==sums['common']['net']+sums['disagree']['net'] and
                        sums['common']['net']==sums['common_silent']['net']+sums['common_reported']['net'],'Partition')
                if 'geometry' in d:
                    geom=d['geometry'].mean(1);sums['geometry']={}
                    for tag,mask in [('all',masks['all']),('common_error',common&(truth!=live)),('silent',silent)]:
                        sums['geometry'][tag]=geom[mask.any(1)].mean(0).tolist()
                print(part,k,sums['common'],sums['common_silent']['net'],flush=True)
            result[part]=dict(cross_machine_mismatches=int((ref_live!=live).sum()),source=ref['source'],ledger=ledger)
    return dict(parts=result,**decision(report,result,method is not fo),
                source=b.audit.sha(root/'verified.json'),verifier=b.audit.sha(Path(__file__)),
                scope='Action positions, not images. Ground truth defines analysis strata only. Geometry averages images.')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--ndr',action='store_true');a=ap.parse_args();method=fo
    if a.ndr:import ci33_ndr_verify as method
    b.audit.save(a.root/'common.json',check(a.data,a.root,method))
