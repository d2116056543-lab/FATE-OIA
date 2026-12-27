"""Measure common motion and paired flips of the six pre-existing interventions. No fitting."""
import argparse
from pathlib import Path
import numpy as np
from ci33_full_verify import RUN, audit, check, read, axis, dec, count
from ci33_transport import coverage, subsets
from ci33_tail_verify import KEYS


def paired(y,ref,shared,other,cut):
    a=shared-ref; b=other-ref
    base=ref>=cut; left=(shared>=cut)!=base; right=(other>=cut)!=base
    damage=base==y; both=left&right
    def n(x):return int(np.sum(x))
    def energy(x):return float(np.square(x).sum())
    def changes(mask):
        return dict(bits=n(mask),corrected=n(mask&~damage),harmed=n(mask&damage))
    den=max(1.e-16,energy(b));common=changes(both);new=changes(right&~left);absent=changes(left&~right)
    check(common['bits']+new['bits']==n(right) and common['bits']+absent['bits']==n(left),'Inconsistent flips')
    return dict(shared_and_candidate=common,candidate_only=new,shared_only=absent,
                shared_flip_fraction=n(both)/max(n(right),1),shared_harm_fraction=n(both&damage)/max(1,n(right&damage)),
                delta_cosine=float((a*b).sum()/np.sqrt(max(energy(a),1.e-16)*den)),
                mean_shift_fraction=len(b)*energy(b.mean(0))/den,
                relative_residual_energy=energy(b-a)/den,average_delta=b.mean(0).tolist(),
                decision_change=(right.astype(int)*(1-2*base.astype(int))).sum(0).tolist())


def run(data,root):
    v=read(root/'verified.json');e=read(root/'COMPLETE.json');spec=read(data/RUN/'decoder.json')
    check(v['receipt']==audit.sha(root/'COMPLETE.json') and e['files']['pred.npz']==audit.sha(root/'pred.npz'),'Source')
    with np.load(root/'pred.npz',allow_pickle=False) as p:
        y,names,tau=p['y'],p['names'],p['tau'];z={k:axis.read(p[k][:,0],p[k][:,1],spec) for k in KEYS}
    cut=dec.logit(tau);g=np.asarray([Path(x).stem.split('_')[0] for x in names]);seen=coverage(data,names,g)
    check(len(y)==4572 and all(count(y,w>=cut)==v['scores'][k]['f1'] for k,w in z.items()),'Independent score')
    result={}
    for k in KEYS[2:]:
        result[k]={}
        for i,(name,cols) in enumerate([('actions',slice(4)),('reasons',slice(4,25))]):
            r=paired(y[:,cols],z['original'][:,cols],z['shared'][:,cols],z[k][:,cols],cut[cols])
            for stat in ['corrected','harmed']:
                check(r['shared_and_candidate'][stat]+r['candidate_only'][stat]==v['scores'][k][stat][i],'Ledger')
            result[k][name]=r
            print(k,name,r['shared_and_candidate'],r['candidate_only'],round(r['delta_cosine'],5),
                  round(r['mean_shift_fraction'],5),flush=True)
    scoped=subsets(dict(baseline=z['original'],**z),y,g,tau,seen)
    for name,s in scoped.items():print(name,s['n'],[(k,s['scores'][k]['f1'][::2]) for k in ['original','shared','role']])
    return dict(n=len(y),identity=e['identity'],source=audit.sha(root/'verified.json'),script=audit.sha(Path(__file__)),
                scope='Descriptive finite-step differences only. Conditional on shared update, not an additive causal decomposition.',
                paired=result,by_prefix=scoped)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--data',type=Path,required=True);parser.add_argument('--root',type=Path,required=True)
    a=parser.parse_args();audit.save(a.root/'attribution.json',run(a.data,a.root))
