"""NumPy-only check of the archived single-model primary result. Never optimize on labels."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
from ci28_queryswap import CK, PARENT, PRED


def check(ok):
    if not ok:
        raise ValueError('Missing, altered or inconsistent SplitRead result')


def scores(y,pred):
    result=[]
    for sl in (slice(4),slice(4,25)):
        actual=y[:,sl]; guessed=pred[:,sl]
        hit=2*(actual&guessed).sum(0); size=actual.sum(0)+guessed.sum(0)
        result.extend([(hit/np.maximum(1,size)).mean(),hit.sum()/size.sum()])
    return result


def verify(root):
    m,e=[json.loads((root/n).read_bytes()) for n in ('manifest.json','COMPLETE.json')]
    check(PARENT==m['identity']==e['identity'] and e['exact'] and m['test'] and e['test'] and
          not m['independent_test'] and not e['independent_test'] and not m['feature_cache'] and
          e['steps']==6444 and m['train']==16082 and m['held']==4572 and not list(root.glob('*.part')))
    check(e['checkpoints']['reg_12']==CK==hashlib.sha256((root/'reg_12.pth').read_bytes()).hexdigest() and
          e['files']['reg_12']==PRED==hashlib.sha256((root/'reg_12.npz').read_bytes()).hexdigest())
    with np.load(root/'reg_12.npz',allow_pickle=False) as a:
        y=a['y']; z=a['z'].astype(float); tau=a['tau']
        check(y.shape==z.shape==(4572,25) and y.dtype==bool and len(set(a['names']))==4572 and
              np.array_equal(tau,m['tau']) and a['flip_z'].shape==(4572,4))
        native=scores(y,z>0)
        z[:,:4]=.75*z[:,:4]+.25*a['flip_z'][:,[0,1,3,2]].astype(float)
        p=1./(1.+np.exp(-np.clip(z,-80.,80.)))
        check(np.isfinite(p).all() and np.allclose(p,a['p'],rtol=0.,atol=2.e-15) and
              np.array_equal(p>=tau,a['p']>=tau))
        actual=scores(y,p>=tau)
    rows=[r['row'] for r in e['history']]
    check([r['epoch'] for r in rows]==list(range(1,13)) and m['targets']==[.75,.753808,.42,.582839])
    best=max(rows[1:],key=lambda r:(r['scores'][0]+r['scores'][2])/2)
    check(best==e['status']['best'] and best['epoch']==12 and actual==best['scores'] and
          all(x>=t for x,t in zip(actual,m['targets'])))
    return dict(epoch=12,n=len(y),primary=actual,original_strict_half=native,passed=True,
                selection='development test, not an independent test')


if __name__=='__main__':
    print(json.dumps(verify(Path(sys.argv[1]))))
