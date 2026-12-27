"""Independent readout, gate controls, content placebo and diagnostic-only source factorial."""
import json
from pathlib import Path
import numpy as np
from ci33_align_verify import PARENT, OWNER, read, digest, check, archive, axis, dec, audit, cond, count, score, donors, slices
from ci33_coalitions import shapley
from ci33_verify import decompose
from ci33_moments import grammar, population

ARMS=['original','dense','shuffle','benefit','content']
ACR='7cd1ac7409fdccb822fe9d385d97aa44314e9e9b1be0f5e67a1347745011398e'


def protocol(data,root,y,n,tau):
    m,e=[read(root/k) for k in ['manifest.json','COMPLETE.json']]
    ref,_,extra,history=archive(data/'ci29_ci33fine01',y,n,tau)
    check(m['identity']==e['identity']==digest({k:v for k,v in m.items() if k!='identity'}) and e['exact'] and
          (m['fit'],m['outer'],e['steps'],e['n'])==(11646,3124,1556,3124) and not m['uses_test'] and
          not m['feature_cache'] and m['task_init']=='fresh' and all(m[k]==ref[k] for k in ['seed','split','tau'])
          and m['public']==ref['frozen'] and m['arms']==ARMS,'Training protocol')
    plan=m['plan']
    check(all(plan[k]==v for k,v in ref['plan'].items()) and all(plan[k]==v for k,v in dict(
          primary='benefit',secondary='content',coefficient=.25,sharpen=.5,clump=.5,concentration=.2,key_cap=.35,
          extra_parameters=0,start=390,pilot_min_delta=.002,min_action_tp=8,min_raw=.492,min_reason=.5045,
          seed_shift=614707,min_address=20).items()),'Training parameters')
    check(set(m['initial'])==set(e['trained'])==set(e['scores'])==set(ARMS) and len(set(m['initial'].values()))==1
          and len(set(e['trained'].values()))==len(ARMS) and e['trained']['original']==PARENT,'Parent identity')
    check(m['groups']==grammar(population(data,'outer'))[:2] and np.array_equal(m['prior'],extra['prior']),'Prior')
    check({'ci33_credit_trial.py','ci33_credit.py','ci33_witness.py','ci33_increment.py'}<=set(m['source']) and
          all(Path(k).name==k and audit.sha(Path(__file__).parent/k)==v for k,v in m['source'].items()),'Source')
    check(set(e['files'])=={'pred.npz','gradients.json','alignment.json'} and not list(root.glob('*.part')) and
          all(audit.sha(root/k)==v for k,v in e['files'].items()) and audit.sha(root/'last.pth')==e['checkpoint'],'Artifacts')
    log=[json.loads(r) for r in (root/'events.jsonl').read_bytes().splitlines() if b'stdout_lost' not in r]
    cov=[r for r in log if r['event']=='coverage'];updates=[r for r in log if r['event']=='update']
    check(log[0]['identity']==e['identity'] and log[-1]['event']=='complete' and log[-1]['scores']==e['scores'] and
          log[-1]['digest']==e['files']['pred.npz'] and [r['n'] for r in log if r['event']=='eval']==[30,900,1800,2700,3124]
          and len(cov)==4 and all(all(a[k]==b[k] for k in ['epoch','n','step','order']) for a,b in zip(cov,history)),'Timeline')
    expected={*range(100,1557,100),*[389*i+1 for i in range(4)],*[389*i for i in range(1,5)]}
    check({u['step'] for u in updates}==expected and all(len(u['objective'])==5 and np.isfinite(u['objective']).all()
          and (u['epoch']>1 or len(set(u['objective']))==1) for u in updates),'Warmup')
    train={};grad={}
    for i,r in enumerate(cov[1:],1):
        totals=r['totals'];check(totals['original']==history[i]['pairs'],'Pair order')
        for k in ARMS[1:]:
            a=np.asarray(totals[k]);check(a.shape==(12,4) and np.isfinite(a).all() and np.all(a>=0) and
              np.all(a[0]==11646*i) and np.all(a[1]<=a[0]) and np.all(a[2]>=a[3]) and np.all(a[4]+1.e-4>=a[5]) and
              np.all((a[11]>0)&(a[11]<=389*i)),'Training mass')
            np.testing.assert_allclose(a[6],a[{'dense':0,'shuffle':4,'benefit':4,'content':5}[k]],atol=1.e-4,rtol=1.e-6)
            train[k]=dict(mean_retained=(a[1]/a[0]).tolist(),improved=a[2].tolist(),content_improved=a[3].tolist(),
                weighted_credit_ratio=(a[5]/np.maximum(1.e-10,a[4])).tolist(),mean_scale=float(a[11,0]/(389*i)))
    for path in ('gradients.json','alignment.json'):
        q=grad[path]=read(root/path)
        check(set(q)==set(ARMS) and q['original']['max_error']<1.e-5 and all(q[k]['blocked'] and q[k]['tail'] and
              0<q[k]['after']<=.350001 and 0<q[k]['query_ratio']<float('inf') and abs(q[k]['cosine'])<1.00001 and
              abs(q[k]['after']-q[k]['before']*q[k]['scale'])<1.e-6 for k in ARMS[1:]),'Credit boundary')
    return m,e,extra,train,grad


def factorial(root,y,n,tau,baseline):
    # Never publish any of these hybrids as deployable models. The two endpoints must replay exactly.
    m,e=[read(root/k) for k in ('manifest.json','COMPLETE.json')]
    check(m['identity']==e['identity']==ACR and digest({k:v for k,v in m.items() if k!='identity'})==ACR and
          audit.sha(root/'pred.npz')==e['files']['pred.npz'],'ACR identity')
    cut=dec.logit(tau);out={}
    with np.load(root/'pred.npz',allow_pickle=False) as a:
        for k,t in [('names',n),('y',y),('tau',tau)]:np.testing.assert_array_equal(a[k],t)
        for arm in ('lateral','balanced','combined'):
            vals=[];side=[];cases=[]
            for mask in range(8):
                def pick(bit,key):return a[(arm if mask&bit else 'original')+'_'+key]
                views=pick(1,'views');views[:,:,4:]=pick(2,'views')[:,:,4:]
                spec=dict(mirror=.25,tau=tau.tolist(),reflect=dec.PI.tolist(),groups=m['groups'],prior=m['prior'],edges=pick(4,'edges').tolist())
                z=axis.read(views[:,0],views[:,1],spec);p=dec.sigmoid(z);bits=z>=cut
                if mask==0:np.testing.assert_array_equal(z,baseline)
                if mask==7:check(count(y,bits)==e['scores'][arm+'_live'],'Factorial end')
                stats=audit.evaluate(y,bits,p,baseline>=cut);change=decompose(dec.sigmoid(baseline),p,y,tau)
                vals.append([*stats['f1'][::2],*change['rank'],*stats['equal_tp']])
                side.append(stats['per_label']['f1']);cases.append(np.count_nonzero(bits[:,4:]!=(baseline[:,4:]>=cut[4:]),axis=0))
            out[arm]=dict(component_values=shapley(np.asarray(vals),3).tolist(),class_f1=shapley(np.asarray(side),3).tolist(),
                          isolated_bit_flips={k:cases[i].tolist() for k,i in [('action',1),('predicate',2),('edge',4)]},
                          total_change=np.subtract(vals[-1],vals[0]).tolist())
    return dict(diagnostic_only=True,components=['raw_action','raw_predicate','signed_edge'],
                measures=['action_mF1','reason_mF1','action_rank','reason_rank','action_tp','reason_tp'],runs=out,
                source=e['files']['pred.npz'])


def verify(data,root):
    _,meta,y,g,n=cond.load(data,'outer');tau=np.array(meta['tau']);cut=dec.logit(tau)
    m,e,extra,train,grad=protocol(data,root,y,n,tau);check(len(set(g))==1941,'Prefix count')
    live={};alt={};trans={};positions={};frozen={}
    with np.load(root/'pred.npz',allow_pickle=False) as a:
        for k,t in [('names',n),('y',y),('tau',tau)]:np.testing.assert_array_equal(a[k],t)
        j=a['donors'];check(j.shape==(len(n),2,4),'Donor shape');donors(dict(donor=j[:,0],donor_flip=j[:,1]),g)
        for i,k in enumerate(('paired_native','paired_flip')):np.testing.assert_array_equal(a['original_views'][:,i],extra[k])
        def decode(key,offset=None):
            v=a[key+'_views'];w=a[key+'_edges']
            check(v.shape==(len(y),2,25) and np.isfinite(v).all() and w.shape==(4,21) and np.count_nonzero(w)==21 and
                  np.array_equal(abs(w).argmax(0),OWNER) and (w.sum(0)[:15]>0).all() and (w.sum(0)[15:]<0).all(),'Readout')
            if offset:
                x=a[offset];check(x.shape==(len(y),2,4) and np.isfinite(x).all(),'Action intervention');v[:,:,:4]=x
            spec=dict(mirror=.25,tau=tau.tolist(),reflect=dec.PI.tolist(),groups=m['groups'],prior=m['prior'],edges=w.tolist())
            return axis.read(v[:,0],v[:,1],spec)
        for k in ARMS:
            z=live[k]=decode(k);check(count(y,z>=cut)==e['scores'][k],'Score mismatch')
            common=a[k+'_common'];check(common.shape==(3124,2,4) and common.dtype==np.uint8 and common.max()<=96,'Overlap')
            positions[k]=(96-.75*common[:,0]-.25*common[:,1,[0,1,3,2]]).mean(0).tolist()
            trans[k]=decode('original',k+'_transfer');alt[k]={}
            for mode in ('static','same','no_product','no_kl'):
                if mode=='no_kl':
                    v=a[k+'_views'];q=dec.signed_readout(v[:,0],v[:,1],a[k+'_edges'],m['prior']);np.testing.assert_array_equal(q[:,:4],z[:,:4])
                else:q=decode(k,k+'_'+mode)
                s=audit.evaluate(y,z>=cut,dec.sigmoid(z),q>=cut);f1=count(y,q>=cut)
                alt[k][mode]=dict(f1=f1,gain=np.subtract(s['f1'],f1).tolist(),equal_tp=s['equal_tp'])
        np.testing.assert_array_equal(trans.pop('original'),live['original'])
        for k in ['dense','shrink','zero']:frozen[k]=decode('original','base_'+k)
    z=live['original'];ref=count(y,z>=cut);check(ref==read(data/'ci29_ci33fine01/joint_replay.json')['f1'],'Parent drift')
    def bce(x):return np.logaddexp(0.,np.where(y[:,:4],-x[:,:4],x[:,:4]))
    wrong=(z[:,:4]>=cut[:4])!=y[:,:4];good=bce(z)-bce(frozen['dense'])>.05
    strong=good&(bce(frozen['shrink'])-bce(frozen['dense'])>.05)
    check(int(wrong.sum())==2325 and int((wrong&good).sum())==902,'Dense replay changed')
    controls={}
    for k,x in dict(frozen,**{'address_'+k:v for k,v in trans.items()}).items():
        s=audit.evaluate(y,x>=cut,dec.sigmoid(x),z>=cut);controls[k]={a:s[a] for a in ['f1','corrected','harmed','equal_tp']}
    r=score(z,live,y,g,tau,4000);stats=r['scores'];gates={};contrast={}
    for k in ('benefit','content'):
        s=stats[k];cs=contrast[k]={}
        for q in ['original','dense','shuffle']+(['benefit'] if k=='content' else []):
            d=audit.evaluate(y,live[k]>=cut,dec.sigmoid(live[k]),live[q]>=cut)
            cs[q]=dict(equal_tp=d['equal_tp'],delta=np.subtract(s['f1'],stats[q]['f1']).tolist())
        rare=np.flatnonzero((y.sum(0)<100)&(np.arange(25)>=4));changes={}
        for j in ('f1','ap'):
            changes[j]=np.subtract(s['per_label'][j],stats['original']['per_label'][j])[rare]
        gates[k]=dict(action=bool(s['f1'][0]>=ref[0]+.002 and s['equal_tp'][0]>=8),
            reason=s['f1'][2]>=.5045 and alt[k]['no_kl']['f1'][2]>=.492 and s['equal_tp'][1]>=-5,
            rare=bool(not (changes['f1'].mean()<0 and changes['ap'].mean()<0)),
            matched=all(d['delta'][0]>0 and d['equal_tp'][0]>0 for d in cs.values()),
            utility=all(alt[k][q]['gain'][0]>0 and alt[k][q]['equal_tp'][0]>0 for q in ['static','same','no_product']),
            positions=min(positions[k])>=20,transfer=controls['address_'+k]['equal_tp'][0]>0)
    r.update(n=len(n),groups=len(set(g)),identity=m['identity'],independent_test=False,receipt=audit.sha(root/'COMPLETE.json'),
             verifier=audit.sha(Path(__file__)),train=train,gradients=grad,positions=positions,controls=alt,gates=gates,
             slices={k:slices(z,v,y,tau) for k,v in live.items()},contrasts=contrast,interventions=controls,
             placebo=dict(wrong=wrong.sum(0).tolist(),better=(wrong&good).sum(0).tolist(),unique=(wrong&strong).sum(0).tolist()),
             factorial=factorial(root.parent/'ci29_ci33acr02',y,n,tau,z),admit=[k for k,v in gates.items() if all(v.values())])
    return r
