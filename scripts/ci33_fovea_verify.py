"""Replay the crop probe from per-view logits and audit tile controls and quotas."""
import argparse
import json
from pathlib import Path
import numpy as np
from ci33_steer_verify import b,offset


ID='e626e42cc20a736f6842f3c55c9bfa0c2d63aa1ec68980014257534fed1093b9'
REF='417f74bb84c7f725834b2d71da9383725e38b2a7a18d8a8c21e48881ccdf3e34'
ARMS=['innovation','action','shift','fixed','native','shadow','no_interaction']
KEYS=['names','y','views','action','tiles','difference','delta']


def validate(data,root,identity,arms):
    m,e=[b.read(root/f) for f in ['manifest.json','COMPLETE.json']]
    parent=data/'ci29_ci33fine01';ref=b.read(parent/'manifest.json');r=b.read(parent/'COMPLETE.json')
    b.check(m['identity']==e['identity']==identity==b.digest({k:v for k,v in m.items() if k!='identity'}) and
            m['parent']==r['identity'] and m['weight']==r['trained']['paired'] and m['plan']['arms']==arms and
            m['public']==ref['frozen'] and m['split']==ref['split'] and m['spec']==b.read(parent/'joint_replay.json')['spec']
            and b.audit.sha(parent/'pred.npz')==r['files']['pred.npz'] and all(Path(k).name==k and
            b.audit.sha(Path(__file__).with_name(k))==v for k,v in m['source'].items()),'Source or parent mismatch')
    b.check([e['fit'],e['cal'],e['n']]==[11646,1312,3124] and e['exact'] and not list(root.glob('*.part')) and
            not list(root.glob('*.incoming')) and e['files']['pred.npz']==b.audit.sha(root/'pred.npz') and
            m['reference']==REF==b.audit.sha(root.parent/'ci29_ci33steer01/pred.npz'),'Output drift')
    checkpoint=b.audit.sha(root/'last.pth') if (root/'last.pth').exists() else b.read(root/'remote_hashes.json')['last.pth']
    rows=[json.loads(s) for s in (root/'events.jsonl').read_bytes().splitlines() if b'stdout_lost' not in s]
    seq=[('init',None)]+[('fit',i) for i in [30,*range(1500,11646,1500),11646]]+[('frozen',11646)]
    seq+=[('outer',i) for i in (30,1500,3000,3124)]+[('cal',30),('cal',1312),('complete',None)]
    b.check([(v['event'],v.get('n')) for v in rows]==seq and rows[0]['identity']==rows[-1]['identity']==identity
            and checkpoint==e['checkpoint']==rows[-8]['checkpoint'] and rows[-1]['sha']==e['files']['pred.npz'],'Journal')
    return m


def tiles(t,d,n):
    b.check(t.shape==(n,2,4,4,2) and t.dtype==np.uint8 and t.max()<144 and (t[...,0]!=t[...,1]).all() and
            d.shape==(n,2,4,4) and np.isfinite(d).all() and d.min()>=0,'Crop geometry')
    u=t[:,:,0].astype(int);a=t[:,:,1];fixed=[[55,72],[56,71],[67,83],[76,92]]
    np.testing.assert_array_equal(t[:,:,2],u//16*16+(u%16+8)%16)
    np.testing.assert_array_equal(t[:,:,3],np.broadcast_to(fixed,u.shape))
    overlap=(u[...,None]==a[...,None,:]).any(-1).mean(-1)
    return dict(changed_pair=(overlap<1).mean((0,1)).tolist(),overlap=overlap.mean((0,1)).tolist(),
                unique=float(np.mean([len(set(k)) for k in u.reshape(-1,8)])),gap_norm=d.mean((0,1)).tolist())


def loadpart(data,part,d,spec,ref):
    _,m,y,g,names=b.cond.load(data,part);tau=np.asarray(m['tau']);np.testing.assert_array_equal(tau,spec['tau'])
    for key,target in [('names',names),('y',y)]:np.testing.assert_array_equal(d[key],target)
    for k in ['names','y','views','delta']:np.testing.assert_array_equal(d[k],ref[part+'_'+k])
    b.check(d['views'].shape==(len(y),2,25) and np.isfinite(d['views']).all() and
            d['delta'].shape==(len(y),12) and np.isfinite(d['delta']).all(),'View ledger')
    return y,g,tau


def summarize(z,y,g,tau,primary):
    base=z['mass'];cut=b.dec.logit(tau);before=base>=cut;result=b.score(base,z,y,g,tau,4000);ledger={};quota={}
    for k,t in z.items():
        s=result['scores'][k];bits=t>=cut;quota[k]=(b.fixed_volume(t,before)&y).astype(int)
        gain=(quota[k]-quota['mass']).sum(0);b.check(s['equal_tp']==[int(gain[:4].sum()),int(gain[4:].sum())],'Quota')
        ledger[k]=dict(by_label=gain.tolist(),fix=((bits!=before)&(bits==y)).sum(0).tolist(),
                       harm=((bits!=before)&(before==y)).sum(0).tolist(),groups=b.subgroups(y,before,bits),
                       positive_shift=float(bits[:,:4].mean()-before[:,:4].mean()))
        print(k,s['f1'][::2],s['equal_tp'],s['corrected'],s['harmed'],flush=True)
    tests={k:b.sign_test((quota[primary]-q)[:,:4].sum(1),g) for k,q in quota.items() if k!=primary}
    result.update(n=len(y),prefixes=len(set(g)),ledger=ledger,contrasts=tests)
    return result


def scores(v,delta,action,spec):
    corr=offset(v,spec,delta);out={}
    for k,u in [('mass',np.zeros((len(v),4))),*zip(ARMS,action.transpose(1,0,2))]:
        t=v.astype(float);u=u.clip(-1.5,1.5);t[:,0,:4]+=u;t[:,1,:4]+=u[:,[0,1,3,2]]
        a=b.axis.read(t[:,0],t[:,1],spec);a[:,13:]+=corr;out[k]=a
        np.testing.assert_allclose(a[:,:4]-out['mass'][:,:4],u,atol=2.e-12,rtol=0)
    return out


def screen(s,tests,outer):
    a=s['innovation'];base=s['mass'];u=a['equal_tp'][0]
    gates=dict(action=a['f1'][0]>base['f1'][0],reason=a['f1'][2]>=base['f1'][2],quota=u>0)
    if outer:gates.update(minimum=u>=8,prefix=tests['mass']['p']<.05,
                          controls=all(tests[k]['tp']>=3 and tests[k]['p']<.05 for k in ('action','shift','fixed','shadow')))
    return gates


def verify(data,root):
    m=validate(data,root,ID,ARMS);parts={};sources=[]
    with np.load(root/'pred.npz',allow_pickle=False) as f,np.load(root.parent/'ci29_ci33steer01/pred.npz',allow_pickle=False) as ref:
        b.check(set(f.files)=={part+'_'+k for part in ('cal','outer') for k in KEYS},'Archive schema')
        for part in ('outer','cal'):
            d={k:f[part+'_'+k] for k in KEYS};y,g,tau=loadpart(data,part,d,m['spec'],ref);sources.append(set(g))
            diag=tiles(d['tiles'],d['difference'],len(y));da=d['action']
            b.check(da.shape==(len(y),len(ARMS),4) and np.isfinite(da).all(),'Scalar update')
            z=scores(d['views'],d['delta'],da,m['spec']);r=summarize(z,y,g,tau,'innovation')
            r.update(tiles=diag,gates=screen(r['scores'],r['contrasts'],part=='outer'));parts[part]=r
    b.check(not sources[0]&sources[1],'Prefix overlap');gates={k:all(p['gates'].values()) for k,p in parts.items()}
    return dict(n=3124,identity=ID,parts=parts,gates=gates,eligible=all(gates.values()),independent_test=False,
                verifier=b.audit.sha(Path(__file__)),receipt=b.audit.sha(root/'COMPLETE.json'),
                scope='Matched native and shadow tile intervention; same frozen parent, only action corrections fitted. '
                      'The independent replay checks archived outputs, geometry and ledgers, not pixel acquisition.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--root',type=Path,required=True)
    a=p.parse_args();b.audit.save(a.root/'verified.json',verify(a.data,a.root))
