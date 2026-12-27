"""Recompute all ACR scores, intervention deltas and same-prefix-safe diagnostics."""
import json
from pathlib import Path
import numpy as np
from ci33_align_verify import PARENT,OWNER,read,digest,check,archive,axis,dec,audit,cond,count,score,donors,slices
from ci33_moments import grammar,population
from ci33_quartets import plan,validate,estimate,contrasts

ARMS=['original','no_sep','random','opposed','balanced','lateral','combined']
MIX=['random','opposed','balanced','combined']


def protocol(data,root,n,y,tau):
    m,e=[read(root/k) for k in ('manifest.json','COMPLETE.json')]
    ref,_,extra,history=archive(data/'ci29_ci33fine01',y,n,tau)
    check(m['identity']==e['identity']==digest({k:v for k,v in m.items() if k!='identity'}) and
          (m['fit'],m['outer'],e['n'],e['steps'])==(11646,3124,3124,1556) and e['exact'] and
          m['public']==ref['frozen'] and all(m[k]==ref[k] for k in ('seed','split','tau')) and
          not m['feature_cache'] and not m['uses_test'] and m['task_init']=='fresh','Protocol')
    check(m['arms']==ARMS and m['primary']=='balanced' and m['plan']['remix']==.25 and m['plan']['seed_mix']==737521
          and m['plan']['extra_parameters']==0 and all(m['plan'][k]==v for k,v in ref['plan'].items()),'Training intent')
    check(set(e['trained'])==set(m['initial'])==set(ARMS) and len(set(m['initial'].values()))==1 and
          e['trained']['original']==PARENT and len(set(e['trained'].values()))==len(ARMS),'Weight identity')
    check(m['groups']==grammar(population(data,'outer'))[:2] and np.array_equal(m['prior'],extra['prior']),'Priors')
    check(set(e['files'])=={'pred.npz','gradients.json','alignment.json'} and not list(root.glob('*.part')) and
          all(audit.sha(root/k)==v for k,v in e['files'].items()) and audit.sha(root/'last.pth')==e['checkpoint'],'Artifact')
    check({'ci33_acr_trial.py','ci33_acr.py','ci33_ordered.py','ci33_quartets.py','ci33_witness.py'}<=set(m['source'])
          and all(Path(k).name==k and audit.sha(Path(__file__).parent/k)==v for k,v in m['source'].items()),'Source')
    log=[json.loads(line) for line in (root/'events.jsonl').read_bytes().splitlines()]
    log=[v for v in log if v['event']!='stdout_lost'];coverage=[v for v in log if v['event']=='coverage']
    check(log[0]['identity']==e['identity'] and log[-1]['event']=='complete' and log[-1]['scores']==e['scores'] and
          log[-1]['digest']==e['files']['pred.npz'] and len(coverage)==4 and all([v['n'] for v in log if v['event']==k][-1]==3124
          for k in ('eval','quartets')) and all(all(v[k]==r[k] for k in ('epoch','step','n','order')) for v,r in zip(coverage,history)),
          'Incomplete execution')
    updates=[v for v in log if v['event']=='update']
    expected={*range(100,1557,100),*[389*i+1 for i in range(4)],*[389*i for i in range(1,5)]}
    check({v['step'] for v in updates}==expected and all(len(v['objective'])==7 and np.isfinite(v['objective']).all() and
          (v['epoch']>1 or len(set(v['objective']))==1) for v in updates),'Divergent warmup')
    for v,r in zip(coverage[1:],history[1:]):
        t=v['totals'];check(all(t[k]==r['pairs'] for k in ('original','no_sep','lateral')),'Pairing')
        for k in MIX:
            a=np.array(t[k]);check(a.shape==(12,4) and np.isfinite(a).all() and (a>=0).all(),'Count shape')
            np.testing.assert_array_equal(a[:4],t['balanced'][:4]);check(np.min(a[1:3])>0,'No donors')
            if k!='random':np.testing.assert_array_equal(a[[7,8]],a[[2,1]])
        np.testing.assert_array_equal(t['balanced'],t['combined'])
        np.testing.assert_array_equal(t['opposed'][5],t['opposed'][1])
    grads={}
    for name in ['gradients.json','alignment.json']:
        q=read(root/name);check(set(q)==set(ARMS) and q['original']['max_error']<1.e-5 and q['lateral']['lateral'],'Checks')
        for k in MIX:
            check(q[k]['blocked'] and q[k]['active']>0 and set(q[k]['gradients'])=={'query','product','shared','visual'} and
                  all(0<z['relative']<float('inf') and abs(z['cosine'])<=1.0001 for z in q[k]['gradients'].values()),'Gradient')
        grads[name]=q
    mass={}
    for k in MIX:
        a=np.asarray(coverage[-1]['totals'][k]);mass[k]=dict(empty=a[0].tolist(),used=a[1].tolist(),
            used_fraction=(a[1]/a[0]).tolist(),disagree=(a[5]/a[1]).tolist(),target_positive=(a[3]/a[1]).tolist(),
            donor_when_negative=((a[4]-a[9])/np.maximum(1,a[1]-a[3])).tolist(),
            donor_when_positive=[float(a[9,j]/a[3,j]) if a[3,j] else None for j in range(4)])
    return m,e,extra,mass,grads


def verify(data,root):
    _,meta,y,g,n=cond.load(data,'outer');tau=np.array(meta['tau']);cut=dec.logit(tau)
    m,e,extra,mass,grad=protocol(data,root,n,y,tau);check(len(set(g))==1941,'Source groups')
    live={};control={};addresses={};dd={};values={}
    with np.load(root/'pred.npz',allow_pickle=False) as d:
        for k,v in [('names',n),('tau',tau),('y',y)]:np.testing.assert_array_equal(d[k],v)
        donors(d,g);rows=d['rows'];validate(rows,y,g);np.testing.assert_array_equal(rows,plan(y,g))
        check(np.bincount(rows[:,0]).tolist()==[196,246,281,280],'Crossover units')
        for i,k in enumerate(['paired_native','paired_flip']):np.testing.assert_array_equal(d['original_views'][:,i],extra[k])
        for k in ARMS:
            v,w=d[k+'_views'],d[k+'_edges'];common=d[k+'_common']
            check(v.shape==(3124,2,25) and np.isfinite(v).all() and w.shape==(4,21) and np.count_nonzero(w)==21 and
                  np.array_equal(abs(w).argmax(0),OWNER) and (w.sum(0)[:15]>0).all() and (w.sum(0)[15:]<0).all(),'Head')
            check(common.shape==(3124,2,4) and common.dtype==np.uint8 and common.max()<=96,'Overlap')
            addresses[k]=(96-.75*common[:,0]-.25*common[:,1,[0,1,3,2]]).mean(0).tolist()
            spec=dict(prior=m['prior'],groups=m['groups'],mirror=.25,reflect=dec.PI.tolist(),tau=m['tau'],edges=w.tolist())
            z=live[k]=axis.read(v[:,0],v[:,1],spec);control[k]={}
            for mode in ('static','same','no_product','no_kl'):
                if mode=='no_kl':
                    x=dec.signed_readout(v[:,0],v[:,1],w,m['prior']);np.testing.assert_array_equal(x[:,:4],z[:,:4])
                else:
                    q=v.copy();q[:,:,:4]=d[k+'_'+mode];x=axis.read(q[:,0],q[:,1],spec)
                check(count(y,x>=cut)==e['scores'][k+'_'+mode] and np.isfinite(x).all(),'Intervention score')
                s=audit.evaluate(y,z>=cut,dec.sigmoid(z),x>=cut)
                control[k][mode]=dict(f1=count(y,x>=cut),gain=np.subtract(s['f1'],count(y,x>=cut)).tolist(),
                    **{q:s[q] for q in ['corrected','harmed','equal_tp']})
            check(count(y,z>=cut)==e['scores'][k+'_live'],'Live score')
            values[k]=contrasts(d[k+'_values'],rows)['joint']
            dd[k]=[estimate(values[k][rows[:,0]==a]) for a in range(4)]
    check(e['scores']['original_live']==read(data/'ci29_ci33fine01/joint_replay.json')['f1'],'Original drift')
    r=score(live['original'],live,y,g,tau,4000);stats=r['scores'];slic={k:slices(live['original'],z,y,tau) for k,z in live.items()}
    contrasts_by_arm={};gates={}
    for k,keys in [('balanced',['original','no_sep','random','opposed']),('opposed',['original','no_sep','random']),
                   ('lateral',['original']),('combined',['original','lateral','balanced','random'])]:
        versus={};main=stats[k];ctrl=control[k]
        for ref in keys:
            s=audit.evaluate(y,live[k]>=cut,dec.sigmoid(live[k]),live[ref]>=cut);split=slices(live[ref],live[k],y,tau)
            versus[ref]=dict(delta=np.subtract(s['f1'],stats[ref]['f1']).tolist(),equal_tp=s['equal_tp'],
                silent_tp=[split[str(a)+'_empty']['equal_tp'] for a in (2,3)],
                dd_diff=[estimate((values[k]-values[ref])[rows[:,0]==a]) for a in range(4)])
        contrasts_by_arm[k]=versus
        gates[k]=dict(action=main['f1'][0]>=.7565 and main['equal_tp'][0]>=8,
                      reason=main['f1'][2]>=.5045 and ctrl['no_kl']['f1'][2]>=.492 and main['equal_tp'][1]>=-5,
                      match=all(s['delta'][0]>0 and s['equal_tp'][0]>0 and sum(s['silent_tp'])>0 for s in versus.values()),
                      addresses=min(addresses[k])>=20,
                      utility=all(ctrl[q]['gain'][0]>0 and ctrl[q]['equal_tp'][0]>0 for q in ['same','static','no_product']))
    r.update(n=len(n),groups=len(set(g)),identity=m['identity'],independent_test=False,receipt=audit.sha(root/'COMPLETE.json'),
             verifier=audit.sha(Path(__file__)),slices=slic,controls=control,positions=addresses,quartets=dd,mass=mass,
             gradients=grad,contrasts=contrasts_by_arm,gates=gates,admit=[k for k,v in gates.items() if all(v.values())])
    return r
