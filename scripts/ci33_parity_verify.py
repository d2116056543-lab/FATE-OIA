"""Audit all paired RGB heads, including the projection-only and controlled-gradient risks."""
import json
from pathlib import Path
import numpy as np
from ci33_align_verify import PARENT,OWNER,read,digest,check,archive,axis,dec,audit,cond,count,score,slices
from ci33_coalitions import shapley
from ci33_moments import grammar,population
from ci33_verify import decompose

ARMS=['original','sham','joint','guard_sham','guard']
MODES=['zero','no_visual','no_condition','static','no_share','no_exception','no_interaction']


def protocol(data,root,y,n,tau):
    m,e=[read(root/path) for path in ['manifest.json','COMPLETE.json']]
    old,_,extra,history=archive(data/'ci29_ci33fine01',y,n,tau)
    check(m['identity']==e['identity']==digest({k:v for k,v in m.items() if k!='identity'}) and e['exact'] and
          (m['fit'],m['outer'],e['steps'],e['n'])==(11646,3124,1556,3124) and not m['uses_test'] and
          not m['feature_cache'] and m['task_init']=='fresh' and all(m[k]==old[k] for k in ['seed','split','tau'])
          and m['public']==old['frozen'] and m['arms']==ARMS,'Protocol')
    p=dict(old['plan'],primary='joint',protected='guard',pair_budget=48,dim=64,coupling_cap=2.5,pair_init=910229,
           pair_loss=.15,placebo='calibration-only bounded temperature',
           wrong='reversed rows on right; middle row half-shift; same anchor coordinates',min_action=.7568,min_tp=10,
           min_control_tp=5,min_visual_tp=5,min_unique=.30,min_reason=.505,min_reason_tp=-1,min_phi=-.0005,min_rare=-.0015)
    check(m['plan']==p and m['groups']==grammar(population(data,'outer'))[:2] and np.array_equal(m['prior'],extra['prior']),'Parameters')
    check(all(set(a)==set(ARMS) for a in [m['initial'],e['trained'],e['scores'],e['parent'],m['parameters']]) and
          len({m['initial'][k] for k in ARMS[1:]})==1 and len(set(e['trained'].values()))==5 and
          e['trained']['original']==e['parent']['original']==e['parent']['guard']==e['parent']['guard_sham']==PARENT and
          m['parameters']['original']==1108777 and all(m['parameters'][k]==1625577 for k in ARMS[1:]),'Parent or capacity')
    check({'ci33_parity.py','ci33_parity_trial.py','ci33_witness.py','ci33_increment.py'}<=set(m['source']) and
          all(Path(k).name==k and audit.sha(Path(__file__).parent/k)==v for k,v in m['source'].items()),'Source integrity')
    check(set(e['files'])=={'pred.npz','gradients.json','alignment.json'} and not list(root.glob('*.part')) and
          all(audit.sha(root/k)==v for k,v in e['files'].items()) and audit.sha(root/'last.pth')==e['checkpoint'],'Artifacts')
    log=[json.loads(r) for r in (root/'events.jsonl').read_bytes().splitlines() if b'stdout_lost' not in r]
    cov=[r for r in log if r['event']=='coverage'];updates=[r for r in log if r['event']=='update']
    check(log[0]['identity']==e['identity'] and log[-1]['event']=='complete' and log[-1]['scores']==e['scores'] and
          log[-1]['digest']==e['files']['pred.npz'] and [r['n'] for r in log if r['event']=='eval']==[30,900,1800,2700,3124]
          and [r['n'] for r in log if r['event']=='placebo']==[1312] and len(cov)==4 and
          all(all(a[k]==b[k] for k in ['epoch','n','step','order']) for a,b in zip(cov,history)),'Incomplete timeline')
    expected={*range(100,1557,100),*[389*i+1 for i in range(4)],*[389*i for i in range(1,5)]}
    check([u['step'] for u in updates]==sorted(expected) and all(len(u['objective'])==5 and np.isfinite(u['objective']).all()
          and (u['epoch']>1 or len(set(u['objective']))==1) for u in updates),'Update sequence')
    for a,b in zip(cov[1:],history[1:]):check(all(a['totals'][k]==b['pairs'] for k in ARMS),'Pair counts')
    grad={}
    for path in ['gradients.json','alignment.json']:
        q=grad[path]=read(root/path)
        check(set(q)==set(ARMS) and all(x['max_error']<1.e-5 for x in q.values()) and
              all(q[k]['blocked'] and 0<q[k]['minimum_grad']<float('inf') and q[k]['swap']<3.e-6 and
                  q[k]['interaction']<8.e-6 and min(q[k]['avg_abs'])>0 for k in ARMS[1:]),'Gradient or parity')
    return m,e,extra,grad


def shrinkage(x,y):
    # Convex BCE along each axis. This placebo cannot change within-class ranks.
    lo=np.full(4,1.e-8);hi=np.ones(4)
    for _ in range(60):
        mid=.5*(lo+hi);up=((dec.sigmoid(x*mid)-y)*x).sum(0)>0
        hi=np.where(up,mid,hi);lo=np.where(up,lo,mid)
    return .5*(lo+hi)


def reconstruct(e,t,reference,mode):
    st=audit.STATES;l,r=st[:,2],st[:,3];basis=np.stack([l+r,l-r,2*l*r-l-r])
    u=t.astype(float)
    if mode=='zero':u.fill(0)
    if mode in MODES[-3:]:u[:,:,MODES[-3:].index(mode)]=0
    a=e.astype(float)+u@basis
    q=dec.marginal(a.reshape(-1,16),st).reshape(len(t),2,4)
    np.testing.assert_allclose(q,reference,atol=1.e-5,rtol=1.e-6)
    return float(np.abs(q-reference).max())


def compare(z,ref,y,tau):
    c=dec.logit(tau);a=audit.evaluate(y,z>=c,dec.sigmoid(z),ref>=c)
    return dict(delta=np.subtract(a['f1'],count(y,ref>=c)).tolist(),reference=count(y,ref>=c),
                **{k:a[k] for k in ['corrected','harmed','equal_tp']})


def paired_p(y,a,b,g):
    # Prefix-level swap of both predictions; one-sided conditional randomization test.
    _,idx=np.unique(g,return_inverse=True);idx=idx.reshape(-1);n=int(idx.max())+1
    def stats(x):
        out=np.zeros((n,8));np.add.at(out,idx,np.c_[x[:,:4]&y[:,:4],x[:,:4].astype(int)+y[:,:4]])
        return out
    def metric(t):return (2*t[...,:4]/np.maximum(1,t[...,4:])).mean(-1)
    x,v=stats(a),stats(b);t=x.sum(0);u=v.sum(0);actual=metric(t)-metric(u);wins=0
    rng=np.random.default_rng(120366)
    for _ in range(32):
        shift=rng.integers(0,2,(125,n),dtype=np.int8).astype(float)@(v-x)
        wins+=int((metric(t+shift)-metric(u-shift)>=actual-1.e-14).sum())
    return (wins+1)/4001


def verify(data,root):
    _,meta,y,g,n=cond.load(data,'outer');tau=np.array(meta['tau']);cut=dec.logit(tau)
    m,e,extra,grad=protocol(data,root,y,n,tau);check(len(set(g))==1941,'Prefix count')
    _,_,cy,cg,cn=cond.load(data,'cal');check(not set(cg)&set(g),'Placebo contaminated')
    live={};raw={};controls={};geom={};checks={};views={};edges={}
    def decode(v,w):
        spec=dict(prior=m['prior'],groups=m['groups'],mirror=.25,tau=m['tau'],reflect=dec.PI.tolist(),edges=w.tolist())
        return axis.read(v[:,0],v[:,1],spec)
    with np.load(root/'pred.npz',allow_pickle=False) as d:
        for k,val in [('names',n),('y',y),('tau',tau)]:np.testing.assert_array_equal(d[k],val)
        for i,k in enumerate(['paired_native','paired_flip']):np.testing.assert_array_equal(d['original_views'][:,i],extra[k])
        cal=d['cal_views'];names=d['cal_names'];check(cal.shape==(1312,2,25) and np.isfinite(cal).all() and
             len(names)==len(set(names))==1312 and set(cn)==set(names),'Placebo identity')
        np.testing.assert_array_equal(d['cal_y'][names.argsort()],cy[cn.argsort()]);cy=d['cal_y']
        for k in ARMS:
            v=views[k]=d[k+'_views'];w=edges[k]=d[k+'_edges']
            check(v.shape==(len(y),2,25) and np.isfinite(v).all() and w.shape==(4,21) and np.count_nonzero(w)==21 and
                  np.array_equal(abs(w).argmax(0),OWNER) and (w.sum(0)[:15]>0).all() and (w.sum(0)[15:]<0).all(),'Readout')
            z=live[k]=decode(v,w);check(count(y,z>=cut)==e['scores'][k],'Score mismatch')
            raw[k]=dec.signed_readout(v[:,0],v[:,1],w,m['prior'],mode='mirror_only')
            if k=='original':continue
            if k.startswith('guard'):
                np.testing.assert_array_equal(w,edges['original']);np.testing.assert_array_equal(v[:,:,4:],views['original'][:,:,4:])
                np.testing.assert_array_equal(d[k+'_zero'],views['original'][:,:,:4])
            energy=d[k+'_energy'];t=d[k+'_terms'];ch=d[k+'_changed'];u=d[k+'_union']
            check(energy.shape==(3124,2,16) and t.shape==(3124,2,3) and np.isfinite(energy).all() and np.isfinite(t).all()
                  and np.abs(t[:,:,2]).max()<=2.5 and ch.shape==(3124,2,2) and u.shape==(3124,2) and
                  u.min()>=96 and u.max()<=192 and ch.max()<=48,'Pair geometry')
            pair=t[:,1].astype(float)*[1,-1,1];gap=np.abs(t[:,0]-pair)
            geom[k]=dict(mean_abs=np.abs(t).mean((0,1)).tolist(),flip_gap=gap.mean(0).tolist(),
                         union=float(u.mean()),address_change=ch.mean((0,1)).tolist())
            controls[k]={};checks[k]=[reconstruct(energy,t,v[:,:,:4],'live')]
            for mode in MODES:
                a=d[k+'_'+mode];check(a.shape==(3124,2,4) and np.isfinite(a).all(),'Bad intervention')
                if mode in ['zero',*MODES[-3:]]:checks[k].append(reconstruct(energy,t,a,mode))
                alt=v.copy();alt[:,:,:4]=a;z2=decode(alt,w);controls[k][mode]=compare(z,z2,y,tau)
    base=live['original'];before=base>=cut
    check(count(y,before)==read(data/'ci29_ci33fine01/joint_replay.json')['f1'],'Parent mismatch')
    cal_z=decode(cal,edges['original'])[:,:4];factor=shrinkage(cal_z,cy[:,:4]);placebo=base[:,:4]*factor
    def bce(x):return np.logaddexp(0.,np.where(y[:,:4],-x[:,:4],x[:,:4]))
    wrong=(before!=y)[:,:4];check(int(wrong.sum())==2325,'Wrong parent')
    result=score(base,live,y,g,tau,4000);stats=result['scores'];rare=np.flatnonzero(y[:,4:].sum(0)<50)+4
    summary={};gates={};none=~y[:,13:].any(1);different=y[:,2]!=y[:,3]
    check(none.sum()==919 and (none&different).sum()==20,'Reporting slices')
    for k,sham in [('joint','sham'),('guard','guard_sham')]:
        z=live[k];s=stats[k];row=summary[k]={};cf=row['vs_sham']=compare(z,live[sham],y,tau)
        cf['p']=paired_p(y,z>=cut,live[sham]>=cut,g)
        good=wrong&(bce(base)-bce(z)>.05);unique=good&(bce(placebo)-bce(z)>.05)
        row['shrink']=dict(improved=good.sum(0).tolist(),content=unique.sum(0).tolist(),fraction=float(unique.sum()/max(good.sum(),1)))
        row['rare']={str(j):(s['per_label']['f1'][j]-stats['original']['per_label']['f1'][j])/21 for j in rare}
        row['raw']=compare(raw[k],raw['original'],y,tau);sel=row['side_tp']={}
        for tag,part in [('none_equal',none&~different),('none_different',none&different),('different',different)]:
            a=audit.evaluate(y[part],(z>=cut)[part],dec.sigmoid(z[part]),before[part]);sel[tag]=sum(a['per_label']['equal_tp'][2:4])
        vals=[]
        for mask in range(8):
            pick=lambda bit:k if (bit&mask) else 'original'
            vv=views[pick(1)].copy();vv[:,:,4:]=views[pick(2)][:,:,4:];qq=decode(vv,edges[pick(4)])
            if mask==0:np.testing.assert_array_equal(qq,base)
            if mask==7:np.testing.assert_array_equal(qq,z)
            vals.append(count(y,qq>=cut))
        phi=shapley(np.asarray(vals),3);row['action_predicate_edge']=phi.tolist()
        gates[k]=dict(action=s['f1'][0]>=.7568 and s['equal_tp'][0]>=10 and s['delta_ci'][0][0]>0,
                      matched=cf['equal_tp'][0]>=5 and cf['delta'][0]>0 and cf['p']<.05,
                      content=row['shrink']['fraction']>=.30 and s['decomposition']['rank'][0]>0,
                      sides=sel['none_equal']>0 and min(sel['none_different'],sel['different'])>=0,
                      visual=controls[k]['no_visual']['equal_tp'][0]>=5,
                      reason=bool(s['f1'][2]>=.505 and s['equal_tp'][1]>=-1 and phi[1,2]>=-.0005),
                      rare=min(row['rare'].values())>=-.0015)
    result.update(identity=m['identity'],n=len(y),groups=len(set(g)),independent_test=False,receipt=audit.sha(root/'COMPLETE.json'),
                  verifier=audit.sha(Path(__file__)),gates=gates,admit=[k for k,v in gates.items() if all(v.values())],
                  calibration=factor.tolist(),controls=controls,geometry=geom,energy_check=checks,diagnostics=summary,
                  gradients=grad,slices={k:slices(base,z,y,tau) for k,z in live.items()})
    return result
