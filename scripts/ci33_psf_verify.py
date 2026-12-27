"""Independent, NumPy-only readout and matched-control checks for the FFN pilot."""
import json
import math
import random
from pathlib import Path
import numpy as np
from ci33_align_verify import PARENT,OWNER,read,digest,check,archive,axis,dec,audit,cond,count,score,slices
from ci33_parity_verify import compare,paired_p
from ci33_coalitions import shapley
from ci33_moments import grammar,population
from ci33_verify import decompose
from ci33_reflection import ledger

ARMS=['original','random','guided','sham','role']


def protocol(data,root,y,n,tau):
    m,e=[read(root/f) for f in ['manifest.json','COMPLETE.json']]
    old,_,extra,history=archive(data/'ci29_ci33fine01',y,n,tau)
    check(m['identity']==e['identity']==digest({k:v for k,v in m.items() if k!='identity'}) and e['exact'] and e['merged'] and
          (m['fit'],m['outer'],e['steps'],e['n'])==(11646,3124,1556,3124) and not m['uses_test'] and
          not m['feature_cache'] and m['task_init']=='fresh' and all(m[k]==old[k] for k in ['seed','split','tau']) and
          m['public']==old['frozen'] and m['arms']==ARMS and m['primary']=='role','Protocol')
    p=dict(old['plan'],depth=[6,7,10,11,12],rank=6,per_role=2,sham=[14,17,19,20,22,23],adapt_at=779,
        sketch_batches=64,sketch_seed=901842,random_seed=721903,lr_b=.0005,wd_b=.01,spectral=.001,cap=1.,assist=.5,
        action_cap=2.,svd_epsilon=1.e-8,min_action=.757,min_tp=10,min_sham_tp=5,min_active_tp=5,min_reason=.505,
        min_reason_tp=0,min_tail=-.0015,min_raw_phi=-.0005)
    fit=population(data,'outer');check(m['plan']==p and m['groups']==grammar(fit)[:2] and np.array_equal(m['prior'],extra['prior']),'Settings')
    check(set(e['trained'])==set(ARMS)==set(e['scores']) and len(set(e['trained'].values()))==5 and e['trained']['original']==PARENT
          and set(e['projected'])==set(ARMS[1:]) and len(set(e['projected'].values()))==4 and m['head_params']==1108777
          and m['extra_params']==[0,11520,11520,11520,11520],'Parent or capacity')
    check({'ci33_psf.py','ci33_psf_trial.py','ci33_witness.py','ci33_increment.py'}<=set(m['source']) and
          all(Path(k).name==k and audit.sha(Path(__file__).parent/k)==v for k,v in m['source'].items()),'Source')
    check(set(e['files'])=={'pred.npz','gradients.json','alignment.json'} and not list(root.glob('*.part')) and
          all(audit.sha(root/k)==v for k,v in e['files'].items()) and audit.sha(root/'last.pth')==e['checkpoint'],'Artifacts')
    log=[json.loads(r) for r in (root/'events.jsonl').read_bytes().splitlines()]
    log=[r for r in log if r['event']!='stdout_lost'];cov=[r for r in log if r['event']=='coverage']
    check(log[0]['identity']==e['identity'] and log[-1]['event']=='complete' and log[-1]['scores']==e['scores'] and
          log[-1]['digest']==e['files']['pred.npz'] and all(r['identity']==e['identity'] for r in log if r['event']=='init') and
          {r['n'] for r in log if r['event']=='eval'}=={30,*range(300,3124,300),3124},'Timeline')
    for event in history:
        q=[b for b in cov if b['epoch']==event['epoch']];check(q and all(all(b[k]==event[k] for k in ['n','step','order','pairs']) for b in q),'Coverage')
    updates=[r for r in log if r['event']=='update'];expected={*range(50,1557,50),*[389*i+1 for i in range(4)],*[389*i for i in range(1,5)]}
    check({u['step'] for u in updates}==expected,'Update sequence')
    seen={}
    for u in updates:
        t=u['step'];r=t/1556.;lr=.00075*min(1.,r/.08)*(.55+.45*math.cos(math.pi*max(0.,r-.08)/.92))
        check(len(u['objective'])==(1 if t<779 else 5) and np.isfinite(u['objective']).all() and abs(lr-u['lr'])<1.e-12 and
              u['epoch']==(t-1)//389+1 and u['n']==min(11646,30*((t-1)%389+1)) and
              (t!=779 or len(set(u['objective']))==1) and seen.setdefault(t,u['objective'])==u['objective'],'Optimizer or image count')
    grad=read(root/'gradients.json');rec=read(root/'alignment.json');names=read(data/'ci27_scan01'/'data.json')['names']
    exclude=set(cond.load(data,'cal')[3])|set(cond.load(data,'outer')[3]);ids=[i for i,v in enumerate(names) if Path(v).stem.split('_')[0] not in exclude]
    check(len(ids)==11646 and digest(ids)==m['split'][0],'Fit-only selection');random.Random(901842).shuffle(ids)
    check(grad['order']==digest(ids[:1920]) and grad['n']==1920 and grad['batches']==64 and grad['max_error']<1.e-5 and
          any(v['event']=='fork' and v['step']==778 and v['warm']==grad['warm'] and v['order']==grad['order'] for v in log),'Fork')
    check(set(rec['probes'])=={'779','900','1167','1200','1556'} and rec['steps']==778 and set(rec['observed'])=={'role','sham'},'Probe timeline')
    for step,t in rec['probes'].items():
        check(set(t)==set(ARMS[1:]),'Missing branch')
        for key,v in t.items():
            check(np.array(v['update']).shape==(5,3) and np.min(v['update'])>0 and np.min(v['magnitude'])>0 and
                  abs(v['lr']-.0005*next(x['lr'] for x in updates if x['step']==int(step))/.00075)<1.e-12,'Inactive write')
    for t in rec['observed'].values():
        x=np.asarray(t);check(x.shape==(5,3,5) and np.isfinite(x).all() and abs(x).max()<1.00001 and (x[2:]>=0).all()
                              and (x[4]<=x[3]).all(),'Realized alignment')
    return m,e,extra,grad,rec


def verify(data,root):
    _,meta,y,g,n=cond.load(data,'outer');tau=np.asarray(meta['tau']);cut=dec.logit(tau)
    m,e,extra,grad,rec=protocol(data,root,y,n,tau);check(len(set(g))==1941,'Prefix count')
    live={};raw={};controls={};views={};edges={};rates=population(data,'outer').mean(0);details={}
    def decode(v,w):
        spec=dict(prior=m['prior'],groups=m['groups'],mirror=.25,tau=m['tau'],reflect=dec.PI.tolist(),edges=w.tolist())
        return axis.read(v[:,0],v[:,1],spec)
    def before(v,w):return dec.signed_readout(v[:,0],v[:,1],w,m['prior'],mode='mirror_only')
    with np.load(root/'pred.npz',allow_pickle=False) as d:
        for k,val in [('names',n),('y',y),('tau',tau)]:np.testing.assert_array_equal(d[k],val)
        for i,k in enumerate(['paired_native','paired_flip']):np.testing.assert_array_equal(d['original_views'][:,i],extra[k])
        np.testing.assert_array_equal(d['role_basis'],d['guided_basis'])
        for k in ARMS:
            v=views[k]=d[k+'_views'];w=edges[k]=d[k+'_edges'];field=d[k+'_field']
            check(v.shape==field.shape==(len(y),2,25) and np.isfinite(v).all() and np.isfinite(field).all() and
                  w.shape==(4,21) and np.count_nonzero(w)==21 and np.isfinite(w).all() and
                  np.array_equal(abs(w).argmax(0),OWNER) and (w.sum(0)[:15]>0).all() and (w.sum(0)[15:]<0).all(),'Head')
            z=live[k]=decode(v,w);check(count(y,z>=cut)==e['scores'][k],'Independent F1')
            raw[k]=before(v,w);controls[k]={'field':compare(z,decode(field,w),y,tau),'raw':compare(z,raw[k],y,tau)}
            ch=d[k+'_changed'];check(ch.shape==(3124,2,4) and ch.dtype==np.uint8 and ch.max()<=96,'Addresses')
            for mode in ['static','misroute','no_cond','no_visual']:
                a=d[k+'_'+mode];check(a.shape==(3124,2,4) and np.isfinite(a).all(),'Intervention shape')
                alt=v.copy();alt[:,:,:4]=a;controls[k][mode]=compare(z,decode(alt,w),y,tau)
            if k=='original':continue
            a,b=d[k+'_basis'],d[k+'_write'];check(a.shape==(5,6,1536) and b.shape==(5,384,6),'Rank')
            np.testing.assert_allclose(a@a.transpose(0,2,1),np.tile(np.eye(6),(5,1,1)),atol=1.e-5,rtol=0)
            check(np.linalg.norm(b,axis=1).max()<=1.00001 and np.linalg.norm(b,axis=1).min()>0,'Column cap')
            np.testing.assert_allclose(np.linalg.svd(b,compute_uv=False),rec['probes']['1556'][k]['singular'],rtol=1.e-4,atol=1.e-6)
            def loss(q):return np.logaddexp(0.,q*(1.-2.*y)).mean(0)
            changed=[]
            for mode in (['off','off0','off1','off2'] if k in ('role','sham') else ['off']):
                alt=d[k+'_'+mode];check(alt.shape==v.shape and np.isfinite(alt).all(),'Drop ablation')
                ctrl=controls[k][mode]=compare(z,decode(alt,w),y,tau);u=before(alt,w)
                ctrl['raw_bce_drop_minus_live']=(loss(u)-loss(raw[k])).tolist();changed.append(u)
            if k in ('role','sham'):
                bias=loss(changed[1])-loss(changed[2]);overlap=np.flatnonzero((rates[4:13]>=rates[19:].min())&(rates[4:13]<=rates[19:].max()))+4
                details[k]=dict(raw_bias=bias.tolist(),comparable_support=overlap.tolist(),frequency_overlap=float(bias[overlap].mean()),
                                lateral_support=float(bias[13:19].mean()),lateral_limit=float(bias[19:].mean()))
    base=live['original'];check(count(y,base>=cut)==read(data/'ci29_ci33fine01/joint_replay.json')['f1'],'Original changed')
    result=score(base,live,y,g,tau,4000);stats=result['scores'];rare=np.flatnonzero(y[:,4:].sum(0)<50)+4
    v=views['original'];a=decode(np.stack((v[:,0],v[:,0,dec.PI]),1),edges['original'])
    f=decode(np.stack((v[:,1,dec.PI],v[:,1]),1),edges['original']);split=(a>=cut)!=(f>=cut)
    for k,z in live.items():
        stats[k]['reflection']=ledger(z,base,y,cut,split)
        stats[k]['raw_rank']=decompose(dec.sigmoid(raw['original']),dec.sigmoid(raw[k]),y,tau)['rank']
        stats[k]['rare']={str(j):(stats[k]['per_label']['f1'][j]-stats['original']['per_label']['f1'][j])/21 for j in rare}
    z=live['role'];s=stats['role'];matches={};values=[]
    for k in ARMS[:-1]:
        matches[k]=compare(z,live[k],y,tau);matches[k]['p']=paired_p(y,z>=cut,live[k]>=cut,g)
    for mask in range(8):
        pick=lambda bit:'role' if (bit&mask) else 'original'
        v=views[pick(1)].copy();v[:,:,4:]=views[pick(2)][:,:,4:];q=decode(v,edges[pick(4)])
        if mask==0:np.testing.assert_array_equal(q,base)
        if mask==7:np.testing.assert_array_equal(q,z)
        values.append(count(y,q>=cut))
    phi=shapley(np.asarray(values),3);sham=matches['sham'];off=controls['role']['off']
    gates=dict(action=s['f1'][0]>=.757 and s['equal_tp'][0]>=10 and s['delta_ci'][0][0]>0,
        matched=sham['equal_tp'][0]>=5 and sham['delta'][0]>0 and sham['p']<.05,
        active=off['equal_tp'][0]>=5 and off['delta'][0]>0,content=s['decomposition']['rank'][0]>0 and s['raw_rank'][0]>0,
        reason=bool(s['f1'][2]>=.505 and s['equal_tp'][1]>=0 and phi[1,2]>=-.0005),rare=min(s['rare'].values())>=-.0015)
    result.update(identity=m['identity'],n=len(y),groups=len(set(g)),independent_test=False,receipt=audit.sha(root/'COMPLETE.json'),
        verifier=audit.sha(Path(__file__)),gates=gates,admit=all(gates.values()),controls=controls,contrasts=matches,
        roles=details,shapley=phi.tolist(),sketch=grad,alignment=rec,slices={k:slices(base,z,y,tau) for k,z in live.items()})
    return result
