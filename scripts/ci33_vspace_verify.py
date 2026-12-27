"""Immutable replay of fixed-address, old-score-residualized value probes."""
import argparse
import json
from pathlib import Path
import numpy as np
from ci33_ground_verify import audit, check, read, digest, cond, dec, axis, ap
from ci33_comoment_verify import compare
from ci33_reflection import fixed_volume


ARMS = ['value','key','beyond_kv','beyond_v','matched']


def validate(data,root):
    m=read(root/'manifest.json');e=read(root/'COMPLETE.json');p=m['plan']
    parent=data/'ci29_ci33fine01';original=read(parent/'manifest.json')
    check(m['identity']==e['identity']==digest({k:v for k,v in m.items() if k!='identity'}) and e['n']==3124 and
          e['exact'] and m['parent']==original['identity'] and m['weight']==read(parent/'COMPLETE.json')['trained']['paired'] and
          m['split']==original['split'] and m['spec']==read(parent/'joint_replay.json')['spec'] and
          m['public']==original['frozen'] and set(m['basis'])=={'key','value','orthogonal'} and
          all(0<=v<1.e-10 for v in m['basis'].values()), 'Identity or basis')
    check(p==dict(arms=dict(value=[0,128],key=[128,256],beyond_kv=[256,1152],beyond_v=[128,1152],matched=[256,384]),
                  primary='beyond_v',fit=11646,cal=1312,outer=3124,batch=30,mirror=.25,test=False,cache=False,
                  rms=[.15,.35,.70],seed=340033,conditioning='partial Newton step with intercept and 25 original scores removed',
                  selector='single scale by primary calibration BCE, equal action and support weights',
                  gate=dict(action_tp=8,advantage=6,support_ap=.012,permutation_p=.05),bins=20), 'Plan drift')
    check({'ci33_vspace.py','ci33_vspace_trial.py','ci33_witness.py'}<=set(m['source']) and
          all(audit.sha(Path(__file__).with_name(k))==v for k,v in m['source'].items()),'Source')
    check(not list(root.glob('*.part')) and not list(root.glob('*.incoming')) and
          audit.sha(root/'pred.npz')==e['files']['pred.npz'] and audit.sha(root/'last.pth')==e['checkpoint'],'Artifacts')
    logs=[json.loads(s) for s in (root/'events.jsonl').read_bytes().splitlines() if b'stdout_lost' not in s]
    stages=[('init',None)]
    for k,n in [('fit',11646),('cal',1312),('outer',3124)]:
        stages.extend((k,i) for i in [30,*range(1500,n,1500),n])
        if k=='fit':stages.append(('frozen',n))
        if k=='cal':stages.append(('scale',None))
    stages.append(('complete',None))
    check([(q['event'],q.get('n')) for q in logs]==stages and logs[0]['identity']==logs[-1]['identity']==m['identity'] and
          logs[-1]['sha']==e['files']['pred.npz'] and next(q for q in logs if q['event']=='frozen')['checkpoint']==e['checkpoint'],
          'Journal order, counts or checksums')
    return m,e,next(q for q in logs if q['event']=='scale')


def collect(data,f,m,part):
    _,meta,y,g,names=cond.load(data,part); spec=m['spec']
    original=f[part+'_names']; lookup={name:j for j,name in enumerate(original)}; ids=[lookup[k] for k in names]
    check(len(original)==len(lookup)==len(names),'Duplicate input')
    np.testing.assert_array_equal(f[part+'_y'][ids],y); np.testing.assert_array_equal(meta['tau'],spec['tau'])
    views,offset,dx=[f[part+'_'+k][ids] for k in ['views','offset','delta']]
    check(views.shape==(len(y),2,25) and offset.shape==(len(y),8) and
          dx.shape==((1312,5,3,8) if part=='cal' else (3124,5,8)) and
          np.isfinite(dx).all() and (dx.std(0)>0).all(), 'Arrays')
    if part=='outer':
        with np.load(data/'ci29_ci33fine01/pred.npz',allow_pickle=False) as base:
            np.testing.assert_array_equal(base['names'],names)
            for i,k in enumerate(['paired_native','paired_flip']):np.testing.assert_array_equal(views[:,i],base[k])
    z=axis.read(views[:,0],views[:,1],spec); pre=dec.signed_readout(views[:,0],views[:,1],spec['edges'],spec['prior'],mode='mirror_only')
    np.testing.assert_allclose(offset,np.c_[z[:,2:4],pre[:,13:19]],rtol=0.,atol=1.e-11)
    return z,offset,dx,y,g


def permute(offset,delta,g,seed):
    # Only a negative control: rotate scores inside old-score bins across distinct prefixes.
    rng=np.random.default_rng(seed);out=np.zeros_like(delta)
    for j in range(8):
        for ids in np.array_split(np.argsort(offset[:,j],kind='stable'),20):
            ix=rng.permutation(ids); ix=ix[np.argsort(g[ix],kind='stable')]
            maximum=int(np.unique(g[ix],return_counts=True)[1].max()); check(2*maximum<=len(ix),'Dominant prefix')
            src=np.roll(ix,int(rng.integers(maximum,len(ix)-maximum+1)))
            check((g[ix]!=g[src]).all(),'Source collision');out[ix,j]=delta[src,j]
    np.testing.assert_array_equal(np.sort(out,axis=0),np.sort(delta,axis=0));return out


def verify(data,root):
    m,e,scale=validate(data,root); tau=np.array(m['spec']['tau']); primary='beyond_v'
    with np.load(root/'pred.npz',allow_pickle=False) as f:
        _,old,cx,t,cg=collect(data,f,m,'cal')
        o=old[:,None]+cx[:,ARMS.index(primary)]
        loss=np.logaddexp(0.,o)-np.c_[t[:,2:4],t[:,13:19]][:,None]*o
        err=.5*(loss[:,:,:2].mean((0,2))+loss[:,:,2:].mean((0,2)))
        np.testing.assert_allclose(err,scale['bce'],rtol=0.,atol=1.e-12)
        check(int(err.argmin())==scale['index']==e['selected'],'Calibration mismatch')
        z,offset,dx,y,g=collect(data,f,m,'outer')
    check(not set(g)&set(cg),'Overlapping prefixes')
    def support(d):return float(np.mean([ap(y[:,13+j],offset[:,2+j]+d[:,2+j]) for j in range(6)]))
    def update(d):
        v=z.copy();v[:,2:4]+=d[:,:2];v[:,13:19]+=d[:,2:];return v
    baseline=support(np.zeros_like(offset)); check(abs(baseline-.21753583138543978)<1.e-6,'Support baseline')
    delta={k:dx[:,j] for j,k in enumerate(ARMS)}; cutoff=z>=dec.logit(tau)
    def hits(d):return int(((fixed_volume(update(d),cutoff)&y)[:,:4].sum())-((cutoff&y)[:,:4].sum()))
    sham=[permute(offset,delta[primary],g,83431+j) for j in range(64)]
    nulls=[hits(d) for d in sham];delta['shuffle']=sham[0]
    table=compare(z,{k:update(d) for k,d in delta.items()},y,g,tau,primary)
    for k,d in delta.items():table[k]['raw_support_ap']=support(d)
    table['base']['raw_support_ap']=baseline; r=table[primary]; b=table['base']
    permutation_p=(1+sum(t>=r['equal_tp'][0] for t in nulls))/65.
    gates=dict(tp=r['equal_tp'][0]>=8, support=r['raw_support_ap']-baseline>=.012,
               direction=b['primary_vs']['p']<.05, shuffle=permutation_p<.05 and r['equal_tp'][0]-np.mean(nulls)>=6,
               value=table['value']['primary_vs']['tp']>=6 and table['value']['primary_vs']['p']<.05,
               score=r['f1'][0]>b['f1'][0] and r['f1'][2]>=b['f1'][2])
    gates={k:bool(v) for k,v in gates.items()}
    return dict(n=len(y), identity=m['identity'], receipt=audit.sha(root/'COMPLETE.json'), verifier=audit.sha(Path(__file__)),
                calibration=scale,selected_rms=m['plan']['rms'][e['selected']], results=table, independent_test=False,
                shuffle_hits=nulls, shuffle_p=permutation_p, gates=gates, passed=all(gates.values()),
                scope='Fixed positions, linear side-score residuals on a frozen parent. Not a full trained model or saturation proof.')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--data',type=Path,required=True);args=parser.parse_args()
    folder=args.data/'ci29_ci33vspace01'; report=verify(args.data,folder); audit.save(folder/'verified.json',report)
    print(report['gates'])
