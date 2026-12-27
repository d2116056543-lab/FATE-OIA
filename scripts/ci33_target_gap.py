'''Scale of the target in exact TP-for-FP swaps. This never proposes row decisions.'''
import argparse
import math
from pathlib import Path
import numpy as np
from ci33_phase_replay_verify import verify as replay,b
from ci33_full_verify import check_inputs,RUN


def gap(y,pred,target):
    tp=(y&pred).sum(0);fp=(~y&pred).sum(0);fn=(y&~pred).sum(0)
    den=2*tp+fp+fn
    b.check(y.dtype==bool and pred.dtype==bool and (den>0).all(),'Expected binary targets')
    per=2./(len(den)*den);base=float(np.mean(2*tp/den));can=np.minimum(fp,fn)
    order=np.argsort(-per);need=target-base if target-base>1.e-14 else 0.;left=need;alloc=np.zeros_like(tp)
    for j in order:
        alloc[j]=min(int(can[j]),max(0,math.ceil(left/per[j]-1.e-12)));left-=alloc[j]*per[j]
    possible=left<1.e-13
    if possible and need>0:
        b.check((tp+alloc)@per>=target-1.e-13 and (tp+alloc)@per-per[alloc>0].min()<target,'Non-minimal bound')
    rows=[]
    for j in range(len(den)):
        count=max(0,math.ceil(need/per[j]-1.e-12))
        rows.append(dict(index=j,tp=int(tp[j]),fp=int(fp[j]),fn=int(fn[j]),f1=float(2*tp[j]/den[j]),
                         macro_per_swap=float(per[j]),swaps_alone=count if can[j]>=count else None))
    rounds=int(math.ceil(need/per.sum()-1.e-12)) if need else 0
    return dict(f1=base,target=target,shortfall=need,min_swaps=int(alloc.sum()) if possible else None,
                simultaneous_one_each=rounds if np.all(can>=rounds) else None,rows=rows)


def run(data):
    root=data/'ci33_phase_replay01';ref=replay(data,root)
    b.check(ref==b.read(root/'verified.json'),'Independent replay changed')
    m,y,g,names,*_=check_inputs(data,data/RUN);cut=b.dec.logit(m['tau']);report={}
    for key,path in [('late',root),('mass',data/'ci33_mass_replay01')]:
        with np.load(path/'pred.npz',allow_pickle=False) as a:
            np.testing.assert_array_equal(names,a['names']);z=a['z'];d=a['bits'];np.testing.assert_array_equal(d,z>=cut)
        act=gap(y[:,:4],d[:,:4],.76);reason=gap(y[:,4:],d[:,4:],.5004191053925782)
        expected=ref['scores']['f1'] if key=='late' else ref['reference']
        np.testing.assert_allclose([act['f1'],reason['f1']],expected[::2],atol=1.e-14,rtol=0)
        report[key]=dict(actions=act,reasons=reason,sha=b.audit.sha(path/'pred.npz'))
        print(key,'TP-for-FP swaps:',act['min_swaps'],[u['swaps_alone'] for u in act['rows']],reason['min_swaps'],flush=True)
    return dict(n=len(y),prefixes=len(set(g)),independent_test=False,heads=report,verifier=b.audit.sha(Path(__file__)),
                scope='Arithmetic lower bounds on gross swaps with no other errors or class-volume changes. Not a model score or a selector.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);a=p.parse_args()
    b.audit.save(a.data/'ci33_phase_replay01/target_gap_v2.json',run(a.data))
