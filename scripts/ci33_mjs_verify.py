"""Rebuild fitting distributions and independently evaluate the five MJS archives."""
import json
import math
from pathlib import Path
import numpy as np
from ci33_align_verify import PARENT,OWNER,read,digest,check,archive,axis,dec,audit,cond,count,score,slices
from ci33_parity_verify import compare,paired_p,shrinkage
from ci33_coalitions import shapley
from ci33_moments import grammar,population
from ci33_verify import decompose

ARMS=['original','independent','severed','joint','cavity']


def structure(fit,records):
    check(len(records)==2,'Expected both axes')
    for rec,ids,size,off in zip(records,[[0,1,*range(4,13)],[2,3,*range(13,25)]],[100,290],[284,908]):
        x=np.concatenate((fit[:,ids],fit[:,dec.PI][:,ids])).astype(int)
        code=x@(1<<np.arange(len(ids)-1,-1,-1));freq=np.bincount(code)
        s=np.array(rec['states']);check(rec['ids']==ids and s.shape==(size,len(ids)) and np.isin(s,[0,1]).all(),'Axes')
        np.testing.assert_array_equal(s@(1<<np.arange(len(ids)-1,-1,-1)),np.flatnonzero(freq))
        np.testing.assert_array_equal(rec['counts'],freq[freq>0])
        check(len(np.unique(s[:,:2],axis=0))*len(np.unique(s[:,2:],axis=0))==off,'Severed states')
        mu=np.average(s,axis=0,weights=freq[freq>0]+.5);var=mu*(1.-mu)
        np.testing.assert_allclose(rec['omega'],np.clip(np.sqrt(np.median(var)/var),1.,4.),rtol=0,atol=5.e-13)


def protocol(data,root,y,n,tau):
    m,e=[read(root/f) for f in ['manifest.json','COMPLETE.json']]
    old,_,extra,history=archive(data/'ci29_ci33fine01',y,n,tau)
    check(m['identity']==e['identity']==digest({k:v for k,v in m.items() if k!='identity'}) and e['exact'] and
          (m['fit'],m['outer'],e['steps'],e['n'])==(11646,3124,1556,3124) and not m['uses_test'] and
          not m['feature_cache'] and m['task_init']=='fresh' and all(m[k]==old[k] for k in ['seed','split','tau']) and
          m['public']==old['frozen'] and m['arms']==ARMS,'Protocol')
    p=dict(old['plan'],first_aux_step=1,local_start=390,aux_weight=.15,prior_eps=.5,cost=.25,competitor=.5,
           cost_cap=4.,primary='joint',alternative='cavity',min_action=.7568,min_tp=10,min_reason=.5055,
           min_reason_tp=0,min_tail=-.0015,min_control=5,min_raw_phi=-.0005,min_content=.30,extra_params=0)
    fit=population(data,'outer');structure(fit,m['structure'])
    check(m['plan']==p and m['groups']==grammar(fit)[:2] and np.array_equal(m['prior'],extra['prior']),'Settings')
    check(all(set(a)==set(ARMS) for a in [m['initial'],e['trained'],e['scores'],m['parameters']]) and
          len(set(m['initial'].values()))==1 and len(set(e['trained'].values()))==5 and e['trained']['original']==PARENT
          and set(m['parameters'].values())=={1108777},'Parent or capacity')
    check({'ci33_mjs.py','ci33_mjs_trial.py','ci33_witness.py','ci33_increment.py'}<=set(m['source']) and
          all(Path(k).name==k and audit.sha(Path(__file__).parent/k)==v for k,v in m['source'].items()),'Source')
    check(set(e['files'])=={'pred.npz','gradients.json','alignment.json'} and not list(root.glob('*.part')) and
          all(audit.sha(root/k)==v for k,v in e['files'].items()) and audit.sha(root/'last.pth')==e['checkpoint'],'Artifacts')
    log=[json.loads(r) for r in (root/'events.jsonl').read_bytes().splitlines()]
    log=[r for r in log if r['event']!='stdout_lost']
    cov=[r for r in log if r['event']=='coverage'];updates=[r for r in log if r['event']=='update']
    check(log[0]['identity']==e['identity'] and log[-1]['event']=='complete' and log[-1]['scores']==e['scores'] and
          log[-1]['digest']==e['files']['pred.npz'] and [r['n'] for r in log if r['event']=='eval']==[30,900,1800,2700,3124]
          and [r['n'] for r in log if r['event']=='placebo']==[1312] and len(cov)==4 and not cov[0]['totals'] and
          all(all(a[k]==b[k] for k in ['epoch','n','step','order']) for a,b in zip(cov,history)),'Incomplete timeline')
    expected={*range(100,1557,100),*[389*i+1 for i in range(4)],*[389*i for i in range(1,5)]}
    check([u['step'] for u in updates]==sorted(expected),'Update sequence')
    for u in updates:
        t=u['step'];r=t/1556.;lr=.00075*min(1.,r/.08)*(.55+.45*math.cos(math.pi*max(0.,r-.08)/.92))
        check(len(u['objective'])==5 and np.isfinite(u['objective']).all() and abs(lr-u['lr'])<1.e-12 and
              u['epoch']==(t-1)//389+1 and u['n']==min(11646,30*((t-1)%389+1)),'Optimizer or image count')
    for a,b in zip(cov[1:],history[1:]):check(all(a['totals'][k]==b['pairs'] for k in ARMS),'Pair counts')
    probes={str(r['step']):r['stats'] for r in log if r['event']=='probe'}
    check(list(probes)==['1','390','584','1200'] and probes['390']==read(root/'gradients.json') and
          probes['584']==read(root/'alignment.json'),'Missing probe')
    for t,v in probes.items():
        check(set(v)==set(ARMS[int(t=='1'):]),'Probe arms')
        if t!='1':check(v['original']['max_error']<1.e-5,'Baseline readout')
        for i,k in enumerate(ARMS[1:],1):
            q=v[k];check(np.isfinite(list(q.values())).all() and min(q[j] for j in ['base','extra','ratio','action','reason'])>0
                         and abs(q['cosine'])<=1.000001 and q['tail16']>=0,'Inactive auxiliary loss')
            if t=='1':
                np.testing.assert_allclose([q['base'],q['base']+q['extra']],np.array(updates[0]['objective'])[[0,i]],rtol=2.e-6,atol=1.e-6)
    return m,e,extra,probes


def verify(data,root):
    _,meta,y,g,n=cond.load(data,'outer');tau=np.asarray(meta['tau']);cut=dec.logit(tau)
    m,e,extra,grad=protocol(data,root,y,n,tau);check(len(set(g))==1941,'Prefix count')
    _,_,cy,cg,cn=cond.load(data,'cal');check(not set(cg)&set(g),'Calibration contaminated')
    live={};raw={};controls={};views={};edges={};trace={};fields={}
    def decode(v,w):
        spec=dict(prior=m['prior'],groups=m['groups'],mirror=.25,tau=m['tau'],reflect=dec.PI.tolist(),edges=w.tolist())
        return axis.read(v[:,0],v[:,1],spec)
    with np.load(root/'pred.npz',allow_pickle=False) as d:
        for k,val in [('names',n),('y',y),('tau',tau)]:np.testing.assert_array_equal(d[k],val)
        for i,k in enumerate(['paired_native','paired_flip']):np.testing.assert_array_equal(d['original_views'][:,i],extra[k])
        cal=d['cal_views'];names=d['cal_names'];check(cal.shape==(1312,2,25) and np.isfinite(cal).all() and
             len(names)==len(set(names))==1312 and set(cn)==set(names),'Calibration identity')
        np.testing.assert_array_equal(d['cal_y'][names.argsort()],cy[cn.argsort()]);cy=d['cal_y']
        for k in ARMS:
            v=views[k]=d[k+'_views'];w=edges[k]=d[k+'_edges'];field=d[k+'_field']
            check(v.shape==field.shape==(len(y),2,25) and np.isfinite(v).all() and np.isfinite(field).all() and
                  w.shape==(4,21) and np.count_nonzero(w)==21 and np.isfinite(w).all() and
                  np.array_equal(abs(w).argmax(0),OWNER) and (w.sum(0)[:15]>0).all() and (w.sum(0)[15:]<0).all(),'Head')
            z=live[k]=decode(v,w);check(count(y,z>=cut)==e['scores'][k],'Independent F1')
            raw[k]=dec.signed_readout(v[:,0],v[:,1],w,m['prior'],mode='mirror_only')
            f=fields[k]=decode(field,w)
            ch=d[k+'_changed'];check(ch.shape==(3124,2,4) and ch.dtype==np.uint8 and ch.max()<=96,'Addresses')
            trace[k]=(.75*ch[:,0]+.25*ch[:,1,[0,1,3,2]]).mean(0).tolist()
            controls[k]={'field':compare(z,f,y,tau),'unprojected':compare(z,raw[k],y,tau)}
            for mode in ['static','misroute','no_cond','no_visual']:
                a=d[k+'_'+mode];check(a.shape==(3124,2,4) and np.isfinite(a).all(),'Intervention shape')
                alt=v.copy();alt[:,:,:4]=a;z2=decode(alt,w);controls[k][mode]=compare(z,z2,y,tau)
    base=live['original'];before=base>=cut
    check(count(y,before)==read(data/'ci29_ci33fine01/joint_replay.json')['f1'],'Original changed')
    factor=shrinkage(decode(cal,edges['original'])[:,:4],cy[:,:4]);placebo=base[:,:4]*factor
    def bce(x):return np.logaddexp(0.,np.where(y[:,:4],-x[:,:4],x[:,:4]))
    wrong=(before!=y)[:,:4];check(int(wrong.sum())==2325,'Parent errors')
    result=score(base,live,y,g,tau,4000);stats=result['scores'];rare=np.flatnonzero(y[:,4:].sum(0)<50)+4
    summary={};gates={};side=y[:,[13,14,15,19,20,21]].any(1).astype(int)+y[:,[16,17,18,22,23,24]].any(1)
    diff=y[:,2]!=y[:,3];check(np.bincount(side).tolist()==[919,1065,1140] and (diff&(side==0)).sum()==20,'Slices')
    for k in ARMS:
        z=live[k];s=stats[k];row=summary[k]={};pred=z>=cut
        row['asymmetry']=[dict(n=int((side==i).sum()),true=int(((side==i)&diff).sum()),
                               found=int(((side==i)&diff&(pred[:,2]!=pred[:,3])).sum()),
                               false=int(((side==i)&~diff&(pred[:,2]!=pred[:,3])).sum())) for i in range(3)]
        if k=='original':continue
        good=wrong&(bce(base)-bce(z)>.05);unique=good&(bce(placebo)-bce(z)>.05)
        row['shrink']=dict(improved=good.sum(0).tolist(),content=unique.sum(0).tolist(),fraction=float(unique.sum()/max(good.sum(),1)))
        row['rare']={str(j):(s['per_label']['f1'][j]-stats['original']['per_label']['f1'][j])/21 for j in rare}
        row['raw']=compare(raw[k],raw['original'],y,tau);row['field']=compare(fields[k],fields['original'],y,tau)
        row['raw_rank']=decompose(dec.sigmoid(raw['original']),dec.sigmoid(raw[k]),y,tau)['rank']
        values=[]
        for mask in range(8):
            pick=lambda bit:k if (bit&mask) else 'original'
            vv=views[pick(1)].copy();vv[:,:,4:]=views[pick(2)][:,:,4:];qq=decode(vv,edges[pick(4)])
            if mask==0:np.testing.assert_array_equal(qq,base)
            if mask==7:np.testing.assert_array_equal(qq,z)
            values.append(count(y,qq>=cut))
        phi=shapley(np.asarray(values),3);row['action_predicate_edge']=phi.tolist()
        if k not in ['joint','cavity']:continue
        matches=row['contrast']={}
        for control in ['independent','severed']:
            item=matches[control]=compare(z,live[control],y,tau)
            item['p']=paired_p(y,pred,live[control]>=cut,g)
        gates[k]=dict(action=s['f1'][0]>=.7568 and s['equal_tp'][0]>=10 and s['delta_ci'][0][0]>0,
                      matched=all(a['equal_tp'][0]>=5 and a['delta'][0]>0 and a['p']<.05 for a in matches.values()),
                      content=row['shrink']['fraction']>=.30 and s['decomposition']['rank'][0]>0 and row['raw_rank'][0]>0,
                      reason=bool(s['f1'][2]>=.5055 and s['equal_tp'][1]>=0 and phi[1,2]>=-.0005),
                      rare=min(row['rare'].values())>=-.0015)
    result.update(identity=m['identity'],n=len(y),groups=len(set(g)),independent_test=False,receipt=audit.sha(root/'COMPLETE.json'),
                  verifier=audit.sha(Path(__file__)),gates=gates,admit=[k for k,v in gates.items() if all(v.values())],
                  calibration=factor.tolist(),controls=controls,positions_replaced=trace,diagnostics=summary,
                  gradients=grad,slices={k:slices(base,z,y,tau) for k,z in live.items()})
    return result
