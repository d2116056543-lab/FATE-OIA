'''Independent 16-state check and fixed-volume audit of the lateral pivot.'''
import argparse
import json
from pathlib import Path
import numpy as np
from ci33_risk_verify import b,offset,protocol,PARTS,PARENT

ARMS = ('pivot','gemini','static','opposite','radial_only')
STATES = np.array([[i>>j&1 for j in range(4)] for i in range(16)])


def tilt(live, change):
    # State bits [0,1] are the minor index. Normalize across lateral assignments only.
    b.check(live.shape[-1]==16 and change.shape==(*live.shape[:-1],2) and
            np.isfinite(change).all() and np.isfinite(live).all(),'Invalid energies')
    old = live.astype(float).reshape(-1,4,4)
    after = old + (change.astype(float)@STATES[:,2:].T).reshape(old.shape)
    def mass(x):return np.logaddexp.reduce(x,axis=1,keepdims=True)
    saved = mass(old)
    joint = after - mass(after) + saved
    np.testing.assert_allclose(saved,mass(joint),atol=1.e-12,rtol=0)
    np.testing.assert_allclose(joint-joint[:,:1],after-after[:,:1],atol=1.e-12,rtol=0)
    return joint.reshape(live.shape)


def marginal(e):return b.dec.marginal(e.reshape(-1,16),STATES).reshape(*e.shape[:-1],4)


def shifted(v,energy,shift):
    diff=marginal(tilt(energy,shift))-marginal(energy)
    np.testing.assert_allclose(diff[:,:,:2],0.,rtol=0,atol=1.e-12)
    out=v.astype(float);out[:,:,2:4]+=diff[:,:,2:4]
    return out


def decode(view,spec,dx):
    z=b.axis.read(view[:,0],view[:,1],spec)
    z[:,13:]+=offset(view,spec,dx)
    return z


def comparison(z,y,g,tau,primary,stats):
    base=z['original'];cut=b.dec.logit(tau);ref=base>=cut
    report=b.score(base,z,y,g,np.asarray(tau),4000);scores=report['scores'];q={}
    for k,t in z.items():
        np.testing.assert_array_equal(t[:,:2],base[:,:2]);np.testing.assert_array_equal(t[:,4:13],base[:,4:13])
        q[k]=(b.fixed_volume(t,ref)&y).astype(int);d=q[k]-q['original'];r=scores[k]
        b.check(r['equal_tp']==[int(d[:,:4].sum()),int(d[:,4:].sum())],'Volume mismatch')
        r.update(each=d.sum(0).tolist(),sign=b.sign_test(d[:,:4].sum(1),g),
                 change_rate=float(((t[:,2:4]>=cut[2:4]).mean()-ref[:,2:4].mean())),
                 ap=[b.ap(y[:,j],t[:,j]) for j in range(4)])
        print(len(y),k,r['f1'][::2],r['equal_tp'],r['each'][:4],r['corrected'],r['harmed'],flush=True)
    report.update(n=len(y),prefixes=len(set(g)),stats=stats,
                  tests={k:b.sign_test((q[primary]-v)[:,:4].sum(1),g) for k,v in q.items() if k!=primary})
    return report


def prepare(data,part,m,e,ref,f):
    _,meta,y,g,names=b.cond.load(data,part);p=part+'_';tau=m['tau']
    for a in (f[p+'names'],ref[p+'names']):np.testing.assert_array_equal(a,names)
    np.testing.assert_array_equal(ref[p+'y'],y);np.testing.assert_array_equal(meta['tau'],tau)
    v=f[p+'views'];energy=f[p+'energy'].astype(float);dx=f[p+'delta']
    b.check(v.shape==(len(y),2,25) and dx.shape==(len(y),12) and abs(dx).max()<=1.5
            and energy.shape==(len(y),2,16),'Readout dimensions')
    np.testing.assert_allclose(marginal(energy),v[:,:,:4],atol=1.e-5,rtol=0)
    spec=dict(edges=ref['original_edges'],prior=m['prior'],tau=tau,groups=m['groups'],mirror=.25,reflect=b.dec.PI)
    base=decode(v,spec,dx);source=decode(ref[p+'original_views'],spec,ref[p+'original_delta'])
    cut=b.dec.logit(tau);err=int(((source>=cut)!=(base>=cut)).sum())
    b.check(b.count(y,source>=cut)==e['scores'][part]['original'],'Reference score')
    return y,g,tau,spec,v,energy,dx,dict(original=base),dict(device_bits=err,device_max=float(abs(base-source).max()))


def partition(data,part,m,e,ref,f):
    y,g,tau,spec,v,energy,dx,z,stats=prepare(data,part,m,e,ref,f)
    r=f[part+'_ratio'];n=len(y);b.check(r.shape==(n,2,2) and np.isfinite(r).all(),'Radial diagnostic')
    stats.update(flipped=int((r<=-1.).sum()),ratio=np.quantile(r,[.05,.5,.95]).tolist())
    for k in ARMS:
        j=part+'_'+k;shift=f[j+'_shift'];ch=f[j+'_changed']
        b.check(ch.shape==shift.shape==r.shape and ch.dtype==np.uint8 and ch.max()<=96,'Address counts')
        z[k]=decode(shifted(v,energy,shift),spec,dx)
        stats[k]=dict(new_cells=float(ch.mean()),changed=float((ch>0).mean()),
                      mean_abs=float(abs(shift).mean()),mean=float(shift.mean()))
    report=comparison(z,y,g,tau,'pivot',stats);s=report['scores'];a=s['pivot'];o=s['original']
    report['gates']=dict(macro=a['f1'][0]>o['f1'][0],reason=a['f1'][2]>=o['f1'][2] and a['equal_tp'][1]>=0,
             quota=a['equal_tp'][0]>=(8 if part=='outer' else 3),prefix=part!='outer' or a['sign']['p']<.05,
             controls=all(report['tests'][q]['tp']>0 for q in ('static','opposite')),baseline=not stats['device_bits'])
    return report


def verify(data,root):
    m,e,_=protocol(data,data/'ci29_ci33risk01');t=b.read(root/'manifest.json');done=b.read(root/'COMPLETE.json')
    a=t['plan'];sha=b.audit.sha(root/'pred.npz')
    rows=[json.loads(u) for u in (root/'events.jsonl').read_bytes().splitlines()]
    seq=[('init',None)]+[(k,i) for k,n in zip(PARTS,[3124,1312]) for i in (30,*range(600,n,600),n)]+[('complete',None)]
    b.check(t['script']==b.audit.sha(Path(__file__).with_name('ci33_pivot_rgb.py')) and a['primary']=='pivot'
        and a['arms']==list(ARMS) and not a['train'] and not a['test'] and not a['cache'] and a['batch']==30
        and t['parent']==b.audit.sha(data/'ci33_mid01/pilot_head.pth') and a['weight']==PARENT
        and done['manifest']==b.audit.sha(root/'manifest.json') and [done['n'],done['cal']]==[3124,1312]
        and [(r['event'],r.get('n')) for r in rows]==seq and done['sha']==rows[-1]['sha']==sha
        and not list(root.glob('*.part')),'Source, plan or coverage')
    with np.load(data/'ci29_ci33risk01/pred.npz',allow_pickle=False) as ref,np.load(root/'pred.npz',allow_pickle=False) as f:
        np.testing.assert_array_equal(f['states'],STATES)
        out={k:partition(data,k,m,e,ref,f) for k in PARTS}
    return dict(parts=out,sha=sha,verifier=b.audit.sha(Path(__file__)),plan=a,independent_test=False,
                eligible=all(all(s['gates'].values()) for s in out.values()))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--root',type=Path,required=True)
    args=p.parse_args();b.audit.save(args.root/'verified.json',verify(**vars(args)))
