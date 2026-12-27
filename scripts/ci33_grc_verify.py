"""Audit scalar predictions and the independent controls for the CI33 context probe."""
import argparse
import json
from pathlib import Path
import numpy as np
import ci33_bpe_verify as b


ID='d391e40fc230ce90f324e4144fc472406d9b08544d5f4fedee6f610854355526'
ARMS=['context','global','mean','local','orth','no_orth','patch','misplaced']
KEYS=['views','delta','geometry','names','y','coarse','swap','donor','same']


def validate(data,root):
    m,e=[b.read(root/f) for f in ['manifest.json','COMPLETE.json']]
    parent=data/'ci29_ci33fine01';ref=b.read(parent/'manifest.json');r=b.read(parent/'COMPLETE.json')
    b.check(m['identity']==e['identity']==ID==b.digest({k:v for k,v in m.items() if k!='identity'}) and
            m['parent']==r['identity'] and m['weight']==r['trained']['paired'] and m['plan']['arms']==ARMS and
            m['public']==ref['frozen'] and m['split']==ref['split'] and m['spec']==b.read(parent/'joint_replay.json')['spec']
            and b.audit.sha(parent/'pred.npz')==r['files']['pred.npz'] and all(Path(k).name==k and
            b.audit.sha(Path(__file__).with_name(k))==v for k,v in m['source'].items()),'Source or parent mismatch')
    b.check([e['fit'],e['cal'],e['n']]==[11646,1312,3124] and e['exact'] and not list(root.glob('*.part')) and
            not list(root.glob('*.incoming')) and e['files']['pred.npz']==b.audit.sha(root/'pred.npz'),'Output drift')
    checkpoint=(b.audit.sha(root/'last.pth') if (root/'last.pth').exists() else b.read(root/'remote_hashes.json')['last.pth'])
    rows=[json.loads(s) for s in (root/'events.jsonl').read_bytes().splitlines() if b'stdout_lost' not in s]
    seq=[('init',None)]+[('fit',i) for i in [30,*range(1500,11646,1500),11646]]+[('frozen',11646)]
    seq+=[('outer',i) for i in (30,1500,3000,3124)]+[('cal',30),('cal',1312),('complete',None)]
    b.check([(v['event'],v.get('n')) for v in rows]==seq and rows[0]['identity']==rows[-1]['identity']==ID
            and checkpoint==e['checkpoint']==rows[-8]['checkpoint'] and rows[-1]['sha']==e['files']['pred.npz'],'Journal')
    return m,e


def audit_control(g,ids,z,diag):
    n=len(g);b.check(ids.shape==z.shape==(n,4) and np.isfinite(z).all() and len(diag)==4,'Donor input')
    for j in range(4):
        bins=np.array_split(z[:,j].argsort(kind='stable'),8)
        b.check(abs(diag[j][0])<=.03 and 1<=diag[j][1]<=256 and np.array_equal(np.sort(ids[:,j]),np.arange(n))
                and (g!=g[ids[:,j]]).all() and all(set(ids[ix,j])==set(ix) for ix in bins),'Donor drift')


def screen(s,tests,outer):
    a=s['context'];ref=s['live'];u,v=a['equal_tp']
    out=dict(macros=all(a['f1'][j]>ref['f1'][j] for j in (0,2)),volume=min(u,v)>0)
    if outer:
        out.update(minimum=u>=8 and v>=2,controls=all(tests[k]['tp']>=3 and tests[k]['p']<.05
                   for k in ['global','local','orth','patch','misplaced','swap']))
    return out


def partition(data,part,d,spec,diagnostic):
    _,m,y,g,names=b.cond.load(data,part);tau=np.asarray(m['tau']);cut=b.dec.logit(tau);n=len(names)
    for k,v in [('y',y),('names',names)]:np.testing.assert_array_equal(d[k],v)
    np.testing.assert_array_equal(tau,spec['tau']);views=d['views'];delta=d['delta'].astype(float)
    b.check(views.shape==(n,2,25) and delta.shape==(n,len(ARMS),25) and d['swap'].shape==(n,25) and
            all(np.isfinite(a).all() for a in (views,delta,d['swap'])),'Scalar output')
    np.testing.assert_allclose(delta[:,0],d['same'],rtol=1.e-5,atol=1.e-5)
    audit_control(g,d['donor'],d['coarse'],diagnostic)
    if part=='outer':
        with np.load(data/'ci29_ci33fine01/pred.npz',allow_pickle=False) as ref:
            np.testing.assert_array_equal(views,np.stack([ref['paired_native'],ref['paired_flip']],1))
    geom=d['geometry'].astype(float)
    b.check(geom.shape==(n,3,5) and np.isfinite(geom).all() and geom[:,:,:2].min()>=0 and geom[:,:,:2].max()<=1.001
            and np.abs(geom[:,:,2:4]).max()<1.0001 and geom[:,:,4].min()>0 and geom[:,:,4].max()<=5,'Geometry')
    base=b.axis.read(views[:,0],views[:,1],spec);before=base>=cut
    if part=='outer':b.check(b.count(y,before)[::2]==[.7541112320177645,.5054743115460918],'Changed parent')
    z={'live':base,**{k:b.apply(views,spec,delta[:,j]) for j,k in enumerate(ARMS)},'swap':b.apply(views,spec,d['swap'].astype(float))}
    for k,sl in [('action_only',slice(4)),('reason_only',slice(4,25))]:
        update=np.zeros_like(base);update[:,sl]=delta[:,0,sl];z[k]=b.apply(views,spec,update)
    result=b.score(base,z,y,g,tau,4000);ledger={};quota={}
    for k,t in z.items():
        s=result['scores'][k];bits=t>=cut;quota[k]=(b.fixed_volume(t,before)&y).astype(int)
        gain=(quota[k]-quota['live']).sum(0);b.check(s['equal_tp']==[int(gain[:4].sum()),int(gain[4:].sum())],'Quota')
        ledger[k]=dict(by_label=gain.tolist(),fix=((bits!=before)&(bits==y)).sum(0).tolist(),
                       harm=((bits!=before)&(before==y)).sum(0).tolist(),groups=b.subgroups(y,before,bits),
                       rate=float(bits[:,:4].mean()-before[:,:4].mean()))
        print(part,k,s['f1'][::2],s['equal_tp'],flush=True)
    tests={k:b.sign_test((quota['context']-v)[:,:4].sum(1),g) for k,v in quota.items() if k!='context'}
    result.update(n=n,prefixes=len(set(g)),ledger=ledger,contrasts=tests,neutral=diagnostic,
                  geometry_keys=['energy','centered_energy','cls_cos','register_cos','rank'],geometry=geom.mean(0).tolist(),
                  gates=screen(result['scores'],tests,part=='outer'),replay_max=float(abs(d['same']-delta[:,0]).max()))
    print(part,result['gates'],flush=True);return result


def verify(data,root):
    m,e=validate(data,root);parts={};sources=[]
    with np.load(root/'pred.npz',allow_pickle=False) as f:
        b.check(set(f.files)=={part+'_'+k for part in ('cal','outer') for k in KEYS},'Archive schema')
        for part in ('outer','cal'):
            d={k:f[part+'_'+k] for k in KEYS};sources.append(set(Path(v).stem.split('_')[0] for v in d['names']))
            parts[part]=partition(data,part,d,m['spec'],e['control'][part])
    b.check(not sources[0]&sources[1],'Prefix overlap')
    gates={k:all(p['gates'].values()) for k,p in parts.items()}
    return dict(n=3124,identity=ID,parts=parts,gates=gates,eligible=all(gates.values()),independent_test=False,
                verifier=b.audit.sha(Path(__file__)),receipt=b.audit.sha(root/'COMPLETE.json'),
                scope='Frozen addresses and one Fisher step. Swap controls modulation only; fixed projection and readout. '
                      'Aggregate geometry is not a foreground label. No retrained query or development example.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--root',type=Path,required=True)
    a=p.parse_args();b.audit.save(a.root/'verified.json',verify(a.data,a.root))
