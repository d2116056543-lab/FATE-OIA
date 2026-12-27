"""Read-only checks for isolated action reads and spatial versus capacity controls."""
import json
from pathlib import Path
import numpy as np
from ci33_align_verify import PARENT, OWNER, read, digest, check, archive, axis, dec, audit, cond, count, score, donors, slices
from ci33_verify import decompose
from ci33_moments import grammar, population

ARMS=['original','private','scrambled','spatial','boundary']


def protocol(data,root,y,n,tau):
    m,e=[read(root/f) for f in ('manifest.json','COMPLETE.json')]
    old,_,extra,history=archive(data/'ci29_ci33fine01',y,n,tau)
    arms=m['arms'];params=m['parameters'];init=m['initial'];plan=m['plan']
    check(arms==ARMS+['private_lat'] and e['exact'] and
          m['identity']==digest({k:v for k,v in m.items() if k!='identity'})==e['identity'] and
          (m['fit'],m['outer'],e['steps'],e['n'])==(11646,3124,1556,3124) and not m['uses_test'] and
          not m['feature_cache'] and m['task_init']=='fresh' and m['public']==old['frozen'] and
          all(m[k]==old[k] for k in ('tau','seed','split')),'Trial identity')
    required=dict(primary='spatial',alternative='boundary',depth=[3,7,12],pool=384,band=.25,radius=.1,
                  projection=32,seed_perm=99157,seed_conv=38133,thresholds='inherited',min_reason=.505,
                  min_tp_reason=-1,tail_n=50,tail_contribution=-.002,min_action=.7568,min_tp_action=10,
                  min_tp_spatial=5,min_tp_boundary=4)
    check(plan==dict(old['plan'],**required) and m['groups']==grammar(population(data,'outer'))[:2]
          and np.array_equal(m['prior'],extra['prior']),'Prior or settings')
    check(all(set(v)==set(arms) for v in [params,init,e['trained'],e['scores']]) and
          init['private']==init['boundary']==init.get('private_lat',init['private']) and
          init['scrambled']==init['spatial'] and len(set(init.values()))==3 and
          params['private']==params['boundary']==params.get('private_lat',1404457)==1404457 and
          params['spatial']==params['scrambled']==1491721 and params['private']-params['original']==295680 and
          e['trained']['original']==PARENT and len(set(e['trained'].values()))==len(arms),'Unmatched heads')
    check({'ci33_sd_trial.py','ci33_sd.py','ci33_witness.py','ci33_spatial.py','ci33_increment.py'}<=set(m['source']) and
          all(Path(k).name==k and audit.sha(Path(__file__).parent/k)==v for k,v in m['source'].items()),'Trial source')
    check(set(e['files'])=={'pred.npz','gradients.json','alignment.json'} and not list(root.glob('*.part')) and
          all(audit.sha(root/k)==v for k,v in e['files'].items()) and audit.sha(root/'last.pth')==e['checkpoint'],'Artifacts')
    log=[json.loads(line) for line in (root/'events.jsonl').read_bytes().splitlines() if b'stdout_lost' not in line]
    cov=[r for r in log if r['event']=='coverage'];updates=[r for r in log if r['event']=='update']
    check(log[0]['identity']==e['identity'] and log[-1]['event']=='complete' and log[-1]['scores']==e['scores'] and
          log[-1]['digest']==e['files']['pred.npz'] and [r['n'] for r in log if r['event']=='eval']==[30,900,1800,2700,3124]
          and len(cov)==4 and all(all(a[k]==b[k] for k in ['epoch','n','step','order']) for a,b in zip(cov,history)),'Timeline')
    steps={*range(100,1557,100),*[389*i+1 for i in range(4)],*[389*i for i in range(1,5)]}
    check([u['step'] for u in updates]==sorted(steps) and all(len(u['objective'])==len(arms) and np.isfinite(u['objective']).all()
          and (u['epoch']>1 or len(set(u['objective']))==1) for u in updates),'Warmup or timeline')
    for a,b in zip(cov[1:],history[1:]):
        check(all(a['totals'][k]==b['pairs'] for k in arms),'Label pair drift')
    grad={}
    for path in ['gradients.json','alignment.json']:
        q=grad[path]=read(root/path)
        check(set(q)==set(arms) and all(x['max_error']<1.e-5 for x in q.values()) and
              all(q[k]['blocked'] and 0<q[k]['minimum_grad']<float('inf') and
                  (q[k]['outside']>0 if k=='boundary' else q[k]['outside']==0) for k in arms[1:]),'Gradient violation')
    return m,e,extra,grad


def verify(data,root):
    _,meta,y,g,n=cond.load(data,'outer');tau=np.array(meta['tau']);cut=dec.logit(tau)
    m,e,extra,grad=protocol(data,root,y,n,tau);check(len(set(g))==1941,'Prefix count')
    live={};raw={};details={};trace={};discard={};arms=m['arms']
    def compare(z,ref):
        stats=audit.evaluate(y,z>=cut,dec.sigmoid(z),ref>=cut)
        return dict(f1=stats['f1'],delta=np.subtract(stats['f1'],count(y,ref>=cut)).tolist(),
                    rank=decompose(dec.sigmoid(ref),dec.sigmoid(z),y,tau)['rank'],
                    **{k:stats[k] for k in ('corrected','harmed','equal_tp')})
    def mix(a):
        check(a.shape==(len(n),2,4) and np.isfinite(a).all(),'Paired positions')
        return (.75*a[:,0]+.25*a[:,1,[0,1,3,2]]).mean(0).tolist()
    with np.load(root/'pred.npz',allow_pickle=False) as d:
        for k,t in [('names',n),('y',y),('tau',tau)]:np.testing.assert_array_equal(d[k],t)
        j=d['donors'];check(j.shape==(len(n),2,4),'Donor shape');donors(dict(donor=j[:,0],donor_flip=j[:,1]),g)
        for i,k in enumerate(('paired_native','paired_flip')):np.testing.assert_array_equal(d['original_views'][:,i],extra[k])
        def changes(k):
            a=d[k];check(a.dtype==np.uint8 and a.max()<=96,'Hard read budget');return mix(96-a)
        trace['boundary_vs_private']=changes('boundary_vs_private')
        for k in arms:
            v=d[k+'_views'];w=d[k+'_edges']
            check(v.shape==(len(y),2,25) and np.isfinite(v).all() and w.shape==(4,21) and np.count_nonzero(w)==21 and
                  np.array_equal(abs(w).argmax(0),OWNER) and (w.sum(0)[:15]>0).all() and (w.sum(0)[15:]<0).all(),'Readout')
            spec=dict(mirror=.25,tau=tau.tolist(),reflect=dec.PI.tolist(),groups=m['groups'],prior=m['prior'],edges=w.tolist())
            z=live[k]=axis.read(v[:,0],v[:,1],spec);check(count(y,z>=cut)==e['scores'][k],'Score mismatch')
            raw[k]=dec.signed_readout(v[:,0],v[:,1],w,m['prior'],mode='mirror_only')
            mass=d[k+'_discard'];check(mass.min()>=-1.e-6 and mass.max()<=1,'Discarded mass');discard[k]=mix(mass)
            row=details[k]={};trace[k]={}
            modes=['static','same','no_product']+(['off','drop3','drop7','drop12'] if k in ('spatial','scrambled') else [])
            for mode in modes:
                key=k+'_'+mode;a=d[key];u=v.copy()
                if mode in ('static','same','no_product'):
                    check(a.shape==(len(n),2,4),'Action shape');u[:,:,:4]=a
                else:
                    check(a.shape==v.shape,'Packed views');np.testing.assert_array_equal(v[:,:,4:],a[:,:,4:]);u=a
                check(np.isfinite(u).all(),'Nonfinite ablation')
                if mode!='no_product':trace[k][mode]=changes(key+'_common')
                q=axis.read(u[:,0],u[:,1],spec);r=row[mode]=compare(z,q)
                r.update(control=count(y,q>=cut),raw_reason_flips=0,
                         deployed_reason_flips=np.count_nonzero((q>=cut)[:,4:]!=(z>=cut)[:,4:],axis=0).tolist(),
                         mean_abs_reason_logit=float(np.abs(q[:,4:]-z[:,4:]).mean()))
            row['no_kl']=count(y,dec.signed_readout(v[:,0],v[:,1],w,m['prior'])>=cut)
    z=live['original'];check(count(y,z>=cut)==read(data/'ci29_ci33fine01/joint_replay.json')['f1'],'Parent drift')
    result=score(z,live,y,g,tau,4000);stats=result['scores'];rare=np.where(y[:,4:].sum(0)<50)[0]+4
    gates={};contrasts={};raw_check={};tail={};subs={}
    for k in arms:
        s=stats[k];b=stats['original'];subs[k]=slices(z,live[k],y,tau)
        rr=raw_check[k]=compare(raw[k],raw['original'])
        tail[k]={str(j):(s['per_label']['f1'][j]-b['per_label']['f1'][j])/21 for j in rare}
        cs=contrasts[k]={q:compare(live[k],live[q]) for q in ['original','private','scrambled'] if q!=k}
        if k in ('original','scrambled'):continue
        gates[k]=dict(reason=s['f1'][2]>=.505 and s['equal_tp'][1]>=-1,raw_preserved=rr['rank'][1]>=0,
                      rare=min(tail[k].values())>=-.002,action=s['f1'][0]>=.7568 and s['equal_tp'][0]>=10,
                      addresses=min(trace[k]['same'])>=20,query=details[k]['same']['delta'][0]>0 and details[k]['same']['equal_tp'][0]>0)
        if k=='spatial':
            gates[k].update(matched=all(cs[q]['delta'][0]>0 and cs[q]['equal_tp'][0]>=5 for q in ('private','scrambled')),
                         lateral=all(subs[k][str(a)+'_'+r]['equal_tp']>0 for a in [2,3] for r in ['empty','reported']))
        if k=='boundary':
            gates[k].update(private=cs['private']['equal_tp'][0]>=4 and cs['private']['rank'][0]>0 and cs['private']['delta'][0]>0,
                         mass=all(discard[k][a]<discard['private'][a] for a in [2,3]),
                         changed=sum(trace[k]['same'][2:])>sum(trace['private']['same'][2:]))
    result.update(n=len(y),groups=len(set(g)),identity=m['identity'],independent_test=False,gradients=grad,
                  receipt=audit.sha(root/'COMPLETE.json'),verifier=audit.sha(Path(__file__)),controls=details,
                  raw=raw_check,rare_contribution=tail,positions=trace,discard=discard,slices=subs,
                  contrasts=contrasts,gates=gates,admit=[k for k,v in gates.items() if all(v.values())])
    return result
