"""Is annotation frequency the actual amplitude of the predicate gate? No fitting."""
import argparse
from pathlib import Path
import numpy as np
from ci33_witness import OWNER
from ci33_pivot_verify import b,protocol,PARTS
from ci33_full_verify import check_inputs,RUN
from ci33_phase_replay_verify import HEAD,PACK
from ci33_mid_probe import atomic


def measure(views,y):
    # The pre-action amplitude is per-view, not the final probability or the
    # margin after applying the independent action-to-reason message.
    gate=b.dec.sigmoid(views[:,0,4:].astype(float));p=y[:,4:].astype(bool)
    q=y[:,:4][:,OWNER].astype(bool);q[:,15:]=~q[:,15:]
    def one(mask):
        arr=gate[mask]
        if not len(arr):return dict(n=0)
        return dict(n=len(arr),avg=float(arr.mean()),quantile=np.quantile(arr,[.1,.5,.9]).tolist(),
                    below02=float((arr<.02).mean()),below05=float((arr<.05).mean()))
    def group(scope):
        m=np.zeros_like(p);m[:,scope]=True
        return dict(rate=float(p[m].mean()),all=one(m),reported=one(m&p),aligned=one(m&~p&q),opposed=one(m&~p&~q))
    def side(i):
        values=gate[:,i:i+3].sum(1);reported=p[:,i:i+3].any(1)
        return {k:dict(n=int(keep.sum()),med=float(np.median(values[keep])),avg=float(values[keep].mean()),
                 all_small=float((gate[keep,i:i+3].max(1)<.05).mean())) for k,keep in
                 [('reported',reported),('no_support_action_true',~reported&q[:,i]),('no_support_action_false',~reported&~q[:,i])]}
    return dict(n=len(y),each=[group(i) for i in range(21)],support=group(slice(9,15)),restrict=group(slice(15,21)),
                left=side(9),right=side(12))


def verify(data):
    risk=data/'ci29_ci33risk01';m,e,_=protocol(data,risk);results={}
    with np.load(risk/'pred.npz',allow_pickle=False) as d:
        for part in PARTS:
            _,_,y,_,names=b.cond.load(data,part);np.testing.assert_array_equal(names,d[part+'_names'])
            np.testing.assert_array_equal(y,d[part+'_y']);results[part]=measure(d[part+'_original_views'],y)
    root=data/'ci33_phase01';ref=data/'ci33_phase_replay01';r=b.read(ref/'verified.json');h=b.read(root/'manifest.json')
    b.check(r['checkpoint']==PACK==b.audit.sha(ref/'ci33_late.pth') and r['head']==HEAD==h['weights']['all'] and
            r['phase']==b.audit.sha(root/'pred.npz') and r['bit_mismatch']==0,'Unverified model')
    _,y,g,names,*_=check_inputs(data,data/RUN)
    with np.load(root/'pred.npz',allow_pickle=False) as d:
        np.testing.assert_array_equal(names,d['names']);results['development']=measure(d['all_views'],y)
    for k,t in results.items():print(k,t['support'],t['left']['no_support_action_true'],t['right']['no_support_action_true'],flush=True)
    return dict(parts=results,model=HEAD,source=r['phase'],verifier=b.audit.sha(Path(__file__)),
                scope='Native sigmoid gates from audit archives. No inference intervention or physical-absence labels; development reused.')


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--data',type=Path,required=True);a.add_argument('--output',type=Path,required=True)
    args=a.parse_args();atomic(args.output,verify(args.data))
