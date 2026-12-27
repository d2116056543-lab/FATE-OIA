"""Verify the late checkpoint's independent RGB pass against stored per-view measurements."""
import argparse
import json
from pathlib import Path
import numpy as np
from ci33_phase_verify import verify as verify_phase
from ci33_full_verify import check_inputs,RUN
from ci33_mass import b,source,readout

PACK='c31afd345c01824abcf056d75002d1b975615be6ad9a34dddaa72ec1c1a007e1'
HEAD='bdefcfd2ca8d6ba23ff61e3b4bb8d1bfbd4f33c7c0dd74a39c6e5a3d5d34bd76'
CODE=('ci33_phase_image.py','ci33_mass_image.py','ci33_phase_rgb.py')


def compare(names,expected,tau,archive):
    b.check(set(archive)=={'names','z','bits'} and archive['bits'].dtype==bool,'Archive schema')
    np.testing.assert_array_equal(names,archive['names'])
    z,bits=archive['z'],archive['bits']
    b.check(z.shape==bits.shape==expected.shape==(len(names),25) and np.isfinite(z).all(),'Invalid logits')
    np.testing.assert_allclose(z,expected,rtol=0,atol=2.e-12)
    np.testing.assert_array_equal(bits,b.dec.sigmoid(z)>=tau)
    np.testing.assert_array_equal(bits,expected>=b.dec.logit(tau))
    return z,bits


def verify(data,root):
    m,e=[b.read(root/k) for k in ('manifest.json','COMPLETE.json')];ck=root/'ci33_late.pth'
    b.check(m['checkpoint']==e['checkpoint']==b.audit.sha(ck)==PACK and ck.stat().st_size==92833498 and
            m['head']==HEAD and m['independent_test'] is False and m['batch']==5 and m['images']==e['n']==4572 and
            m['code']=={k:b.audit.sha(Path(__file__).with_name(k)) for k in CODE} and
            e['manifest']==b.audit.sha(root/'manifest.json') and e['sha']==b.audit.sha(root/'pred.npz') and
            not any(p.suffix in ('.part','.incoming') for p in root.iterdir()),'Replay integrity')
    events=[json.loads(x) for x in (root/'events.jsonl').read_bytes().splitlines()]
    b.check([(r['event'],r.get('n')) for r in events]==[('init',None)]+[('rgb',i) for i in [5,*range(500,4572,500),4572]]+
            [('complete',None)] and events[0]['checkpoint']==PACK and events[-1]['sha']==e['sha'],'Partial replay')
    src=data/'ci33_phase01';ref=verify_phase(data,src);meta=b.read(src/'manifest.json')
    b.check(ref==b.read(src/'verified.json') and meta['weights']['all']==HEAD,'Phase drift')
    manifest,y,g,names,*_=check_inputs(data,data/RUN);tau=np.asarray(manifest['tau'])
    b.check(len(set(names))==4572 and len(set(g))==3914 and y.size==114300,'Population drift')
    _,params=source(data);mu,w=[np.asarray(params['bipolar'][k])[13:,1::2] for k in ('mean','coef')]
    with np.load(src/'pred.npz',allow_pickle=False) as a,np.load(root/'pred.npz',allow_pickle=False) as d:
        np.testing.assert_array_equal(names,a['names']);mom=a['all_moments']
        delta=((.75*mom[:,0]+.25*mom[:,1][:,b.dec.PI[13:]-13]-mu)*w).sum(2).clip(-1.5,1.5)
        rows,error=readout(a['all_views'],meta['specs']['all'],delta)
        z,bits=compare(names,rows['conserved'],tau,d)
    scores=ref['scores']['all'];f1=b.count(y,bits);b.check(f1==scores['f1'],'Score drift')
    result=dict(checkpoint=PACK,head=HEAD,prediction=e['sha'],phase=ref['source'],rows=len(y),bits=y.size,
                prefixes=len(set(g)),bit_mismatch=0,max_abs=float(abs(z-rows['conserved']).max()),mass_error=error,
                scores=scores,reference=ref['scores']['original']['f1'],independent_test=False,
                target_met=f1[0]>=.76 and f1[2]>=.48498845,verifier=b.audit.sha(Path(__file__)),
                scope='Post hoc full head phase contrast. Same training trajectory and reused development set.')
    print('VERIFIED',f1,result['max_abs'],result['bits']);return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--data',type=Path,required=True);parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args();b.audit.save(args.root/'verified.json',verify(args.data,args.root))
