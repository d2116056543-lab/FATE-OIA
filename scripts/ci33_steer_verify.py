"""Independent readout, matched-volume and routing tests for the frozen steering screen."""
import argparse
import json
from pathlib import Path
import numpy as np
import ci33_bpe_verify as b


ID='0e97fe15a52f71462f2c739d661e2919aaddfa574e116dd0601f8148954289cd'
ARMS=['both','query','score','rotate','negative','strong','strong_negative']
KEYS=['names','y','views','action','changed','shift','delta']


def validate(data,root):
    m,e=[b.read(root/f) for f in ['manifest.json','COMPLETE.json']]
    parent=data/'ci29_ci33fine01';ref=b.read(parent/'manifest.json');r=b.read(parent/'COMPLETE.json')
    b.check(m['identity']==e['identity']==ID==b.digest({k:v for k,v in m.items() if k!='identity'}) and
            m['parent']==r['identity'] and m['weight']==r['trained']['paired'] and m['plan']['arms']==ARMS and
            m['public']==ref['frozen'] and m['split']==ref['split'] and m['spec']==b.read(parent/'joint_replay.json')['spec']
            and b.audit.sha(parent/'pred.npz')==r['files']['pred.npz'] and all(Path(k).name==k and
            b.audit.sha(Path(__file__).with_name(k))==v for k,v in m['source'].items()),'Source or parent mismatch')
    b.check([e['fit'],e['cal'],e['n']]==[0,1312,3124] and e['exact'] and not list(root.glob('*.part')) and
            not list(root.glob('*.incoming')) and e['files']['pred.npz']==b.audit.sha(root/'pred.npz'),'Output drift')
    checkpoint=b.audit.sha(root/'last.pth') if (root/'last.pth').exists() else b.read(root/'remote_hashes.json')['last.pth']
    rows=[json.loads(s) for s in (root/'events.jsonl').read_bytes().splitlines() if b'stdout_lost' not in s]
    seq=[('init',None),('outer',30),('outer',3000),('outer',3124),('cal',30),('cal',1312),('complete',None)]
    b.check([(v['event'],v.get('n')) for v in rows]==seq and rows[0]['identity']==rows[-1]['identity']==ID
            and checkpoint==e['checkpoint'] and rows[-1]['sha']==e['files']['pred.npz'],'Journal')
    return m,e


def offset(v,spec,delta):
    # Independently solve each triplet in weighted positive mass coordinates, without using ci33_mass.
    w=np.abs(np.asarray(spec['edges'])[:,9:]).sum(0).reshape(4,3)
    def mass(x):
        raw=b.dec.signed_readout(x[:,0],x[:,1],spec['edges'],spec['prior'],mode='mirror_only')[:,13:]
        return raw,np.logaddexp(0.,raw).reshape(-1,4,3)*w
    orig,a=mass(v);u=v.astype(float);u[:,0,13:]+=delta;u[:,1,13:]+=delta[:,b.dec.PI[13:]-13]
    _,f=mass(u);t=f/f.sum(2,keepdims=True)*a.sum(2,keepdims=True)
    x=(t/w).reshape(-1,12);new=x+np.log(-np.expm1(-x))
    np.testing.assert_allclose((np.logaddexp(0.,new).reshape(-1,4,3)*w).sum(2),a.sum(2),atol=2.e-12,rtol=0)
    return new-orig


def check_arrays(d,n):
    c=d['changed'];s=d['shift'];shape=(n,2,len(ARMS),4)
    b.check(d['views'].shape==(n,2,25) and d['delta'].shape==(n,12) and np.max(np.abs(d['delta']))<=1.5
            and d['action'].shape==s.shape==c.shape==shape and c.dtype==np.uint8 and c.max()<=96 and s.min()>=0
            and all(np.isfinite(d[k]).all() for k in ['views','action','shift','delta']),'Dimensions or values')
    b.check(not c[...,:2].any() and not s[...,:2].any() and not c[:,:,2].any(),'Address leak')
    np.testing.assert_array_equal(c[:,:,0],c[:,:,1])
    for i in [1,2]:np.testing.assert_array_equal(s[:,:,0],s[:,:,i])


def screen(scores,tests,outer):
    a=scores['both'];base=scores['mass'];u=a['equal_tp'][0]
    gates=dict(action=a['f1'][0]>base['f1'][0],reason=a['f1'][2]>=base['f1'][2],quota=u>0)
    if outer:
        gates.update(minimum=u>=8,specific=all(tests[k]['tp']>=3 for k in ('rotate','negative')),
                     prefix=all(tests[k]['p']<.05 for k in ('mass','rotate','negative')))
    return gates


def partition(data,part,d,spec):
    _,m,y,g,names=b.cond.load(data,part);tau=np.asarray(m['tau']);cut=b.dec.logit(tau);n=len(names)
    for k,v in [('y',y),('names',names)]:np.testing.assert_array_equal(d[k],v)
    np.testing.assert_array_equal(tau,spec['tau']);check_arrays(d,n);v=d['views'];outer=part=='outer'
    if outer:
        with np.load(data/'ci29_ci33fine01/pred.npz',allow_pickle=False) as f:
            np.testing.assert_array_equal(v,np.stack([f['paired_native'],f['paired_flip']],1))
    corr=offset(v,spec,d['delta']);live=b.axis.read(v[:,0],v[:,1],spec);base=live.copy();base[:,13:]+=corr
    before=base>=cut;z={'mass':base};routing={}
    for j,k in enumerate(ARMS):
        u=v.copy();u[:,:,:4]=d['action'][:,:,j];t=b.axis.read(u[:,0],u[:,1],spec);t[:,13:]+=corr;z[k]=t
        c=d['changed'][:,:,j,2:];s=d['shift'][:,:,j,2:];a=abs(t[:,:4]-base[:,:4])
        routing[k]=dict(new_cells=float(c.mean()),affected=float((c>0).mean()),shift=float(s.mean()),
                        mean_abs=a.mean(0).tolist(),max_abs=a.max(0).tolist(),images=int((c>0).any((1,2)).sum()))
    result=b.score(base,z,y,g,tau,4000);ledger={};quota={}
    for k,t in z.items():
        s=result['scores'][k];bits=t>=cut;quota[k]=(b.fixed_volume(t,before)&y).astype(int)
        gain=(quota[k]-quota['mass']).sum(0);b.check(s['equal_tp']==[int(gain[:4].sum()),int(gain[4:].sum())],'Quota')
        ledger[k]=dict(by_label=gain.tolist(),fix=((bits!=before)&(bits==y)).sum(0).tolist(),
                       harm=((bits!=before)&(before==y)).sum(0).tolist(),groups=b.subgroups(y,before,bits),
                       ap=[float(b.ap(y[:,i],t[:,i])) for i in range(4)])
        print(part,k,s['f1'][::2],s['equal_tp'],s['corrected'],s['harmed'],flush=True)
    tests={k:b.sign_test((quota['both']-q)[:,:4].sum(1),g) for k,q in quota.items() if k!='both'}
    result.update(n=n,prefixes=len(set(g)),ledger=ledger,contrasts=tests,routing=routing,live=b.count(y,live>=cut),
                  gates=screen(result['scores'],tests,outer))
    return result


def verify(data,root):
    m,e=validate(data,root);parts={};sources=[]
    with np.load(root/'pred.npz',allow_pickle=False) as f:
        b.check(set(f.files)=={part+'_'+k for part in ('cal','outer') for k in KEYS},'Archive schema')
        for part in ('outer','cal'):
            d={k:f[part+'_'+k] for k in KEYS};sources.append(set(Path(v).stem.split('_')[0] for v in d['names']))
            parts[part]=partition(data,part,d,m['spec'])
    b.check(not sources[0]&sources[1],'Prefix overlap');gates={k:all(p['gates'].values()) for k,p in parts.items()}
    return dict(n=3124,identity=ID,parts=parts,gates=gates,eligible=all(gates.values()),independent_test=False,
                verifier=b.audit.sha(Path(__file__)),receipt=b.audit.sha(root/'COMPLETE.json'),
                scope='Frozen pilot, intervention before retrieval and/or scoring. Replays saved view logits, not RGB. '
                      'Changed counts are support set differences, not independent measures of relevance.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--root',type=Path,required=True)
    a=p.parse_args();b.audit.save(a.root/'verified.json',verify(a.data,a.root))
