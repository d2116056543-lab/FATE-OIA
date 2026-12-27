"""Read-only comparison of fixed-support covariance against equal-width controls."""
import argparse
import json
from pathlib import Path
import numpy as np
from ci33_ground_verify import load, digest, read, audit, check, dec, ap, auc
from ci33_verify import score
from ci33_mir_cond import test_delta
from ci33_reflection import fixed_volume
from ci33_dpr_verify import error_ledger


def compare(z, arms, y, g, tau, primary):
    s = score(z, arms, y, g, tau, 2000)
    cut = dec.logit(tau); base = z >= cut
    check(np.allclose(s['baseline']['f1'][::2], [.7541112320177645, .5054743115460918], atol=1.e-12, rtol=0), 'Wrong baseline')
    quiet = ~y[:,13:].reshape(-1,2,2,3).any((1,3))
    result = {}
    for name, pred in {'base':z, **arms}.items():
        equal = fixed_volume(pred, base)
        delta = (equal & y).astype(int)-(base & y).astype(int)
        tp = [int(delta[:,:4].sum()), int(delta[:,4:].sum())]
        row = s['baseline'] if name=='base' else s['scores'][name]
        if name!='base': check(row['equal_tp']==tp, 'Quota ledger mismatch')
        d = error_ledger(y,z,pred,cut)
        support = [ap(y[:,j], pred[:,j]) for j in range(13,19)]
        record = dict(f1=row['f1'], equal_tp=tp, by_label=delta.sum(0).tolist(),
                      silent_tp=int(delta[:,2:4][quiet].sum()), marked_tp=int(delta[:,2:4][~quiet].sum()),
                      support_ap=float(np.mean(support)), support_each=support, correction=d,
                      silent_auc=[auc(y[:,2+j][quiet[:,j]],pred[:,2+j][quiet[:,j]]) for j in range(2)],
                      primary_vs=test_delta(y,arms[primary],base,pred,g))
        if name!='base':
            record.update({k:row[k] for k in ('corrected','harmed','delta_ci')})
            record.update({k:row['decomposition'][k] for k in ('rank','rate')})
        result[name] = record
    return result


def verify(data, root):
    m = read(root/'manifest.json'); end = read(root/'COMPLETE.json'); ref=data/'ci33_ground01'
    check(digest({k:v for k,v in m.items() if k!='identity'})==m['identity']==end['identity'] and end['exact'] and
          end['n']==3124 and m['origin']==audit.sha(ref/'COMPLETE.json') and
          m['weight']==read(ref/'manifest.json')['weight'] and m['encoder']==read(data/'ci29_ci33fine01/manifest.json')['frozen'] and
          m['split']==read(data/'ci33_local_rgb.json')['split'], 'Manifest')
    expected=['mean','variance','self','wrong','cross']
    check(m['plan']==dict(arms=expected, primary='cross',calibration=1312,outer=3124,batch=5,views=[.75,.25],
                          rms=.35, topk=[96,48],test=False,cache=False,
                          fit='single centered Newton residual, original scores fixed',
                          gate=dict(act=.0005,exp=0.,tp=5,control=True,silent_tp=0)), 'Protocol')
    check(all(audit.sha(Path(__file__).with_name(k))==v for k,v in m['code'].items()) and
          audit.sha(root/'coef.npz')==end['coeff'] and audit.sha(root/'pred.npz')==end['pred'] and
          not list(root.glob('*.part')) and not list(root.glob('*.incoming')), 'Artifact drift')
    logs=[json.loads(s) for s in (root/'events.jsonl').read_bytes().splitlines()]
    check(logs[0]['identity']==logs[-1]['identity']==end['identity'] and logs[-1]['event']=='complete' and
          logs[-1]['sha']==end['pred'] and all([b['n'] for b in logs if b['event']==k]==[5,*range(250,n,250),n]
          for k,n in [('cal',1312),('outer',3124)]), 'Coverage')
    a=load(data,ref,'outer');cal=load(data,ref,'cal')
    check(not set(a['group']) & set(cal['group']), 'Calibration overlap')
    with np.load(root/'coef.npz',allow_pickle=False) as f:
        check(set(f.files)==set(expected) and all(f[k].shape==(2,14,128) and np.isfinite(f[k]).all() for k in expected),'Parameters')
    with np.load(root/'pred.npz',allow_pickle=False) as f:
        np.testing.assert_array_equal(f['names'],a['names']); dx=f['delta']
        check(dx.shape==(3124,5,14) and np.isfinite(dx).all() and np.all(dx.std(0)>0.), 'Bad residuals')
    z=a['live']; arms={}; side=[2,3,*range(13,25)]
    for i,k in enumerate(expected):
        v=z.copy(); v[:,side]+=dx[:,i]; arms[k]=v
    table=compare(z,arms,a['y'],a['group'],a['tau'],'cross')
    r=table['cross']; c=table['base']; gates=dict(action=r['f1'][0]-c['f1'][0]>=.0005,
        reason=r['f1'][2]>=c['f1'][2], tp=r['equal_tp'][0]>=5, silent=r['silent_tp']>=0,
        control=all(table[k]['primary_vs']['tp']>0 and table[k]['f1'][0]<r['f1'][0] for k in expected[:-1]))
    return dict(n=len(z), identity=m['identity'], results=table, gates=gates, passed=all(gates.values()),
                independent_test=False, scope='Calibration-only residual scores, no retraining or held-out labels in fitting.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--root',type=Path,required=True);args=parser.parse_args()
    out=verify(**vars(args));audit.save(args.root/'verified.json',out)
    print(out['gates'])
    for k,v in out['results'].items():print(k,v['f1'][::2],v['equal_tp'],v['silent_tp'],v['support_ap'])
