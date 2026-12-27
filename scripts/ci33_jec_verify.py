"""Archive replay for the eight JEC heads, including intervention and matched-count ledgers."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from ci33_dpr_verify import (PARENT, OWNER, read, digest, check, archive, axis, dec, audit, cond,
                             count, score, grammar, population, error_ledger, compare, paired_p)
from ci33_mid_verify import ap
from ci33_reflection import fixed_volume
from ci33_mir_cond import test_delta

ARMS=['original','pair','aligned','sham','project','joint','select','permuted']
PROTECTED=['project','joint','sham','select','permuted']
PAIRS=[[0,1],[0,2],[0,3],[1,2],[1,3],[2,3]]
NO_PAIR=['original','project']
ACTIVE=['original','joint','select','sham','permuted']


def protocol(data,root,y,n,tau):
    m,e=[read(root/k) for k in ['manifest.json','COMPLETE.json']]
    base,_,extra,history=archive(data/'ci29_ci33fine01',y,n,tau)
    check(m['identity']==e['identity']==digest({k:v for k,v in m.items() if k!='identity'}) and e['exact'] and
          m['arms']==ARMS and [m['fit'],m['outer'],e['steps'],e['n']]==[11646,3124,1556,3124] and
          not m['uses_test'] and not m['feature_cache'] and m['task_init']=='fresh' and
          m['public']==base['frozen'] and all(m[k]==base[k] for k in ['seed','split','tau']), 'Protocol')
    expected=dict(parent=base['plan'],arms=ARMS,order=PAIRS,tie=[0,1,1,2,2,3],wrong=[5,3,4,1,2,0],cap=.5,
                  project=PROTECTED,epsilon=1.e-8,first_active=390,
                  train_alignment='final and action pair term only; select lateral unreported only',
                  static='mean pair coupling on 1312 calibration images, two views separately',
                  primary=['joint','select'],comparison=['sham','permuted'],selection='fixed epoch 4')
    check(m['plan']==expected and m['groups']==grammar(population(data,'outer'))[:2] and
          np.array_equal(m['prior'],extra['prior']),'Settings drift')
    check(set(m['initial'])==set(e['trained'])==set(e['scores'])==set(ARMS) and len(set(m['initial'].values()))==1 and
          m['parameters']=={k:1108777+(0 if k in NO_PAIR else 512) for k in ARMS} and
          e['trained']['original']==PARENT and len(set(e['trained'].values()))==len(ARMS),'Wrong or duplicate weights')
    check({'ci33_jec.py','ci33_jec_trial.py','ci33_mjs_trial.py','ci33_witness.py','ci33_dpr.py'}<=set(m['source']) and
          all(Path(k).name==k and audit.sha(Path(__file__).parent/k)==v for k,v in m['source'].items()),'Source')
    check(set(e['files'])=={'pred.npz','gradients.json','alignment.json'} and not list(root.glob('*.part')) and
          all(audit.sha(root/k)==v for k,v in e['files'].items()) and audit.sha(root/'last.pth')==e['checkpoint'],'Files')
    log=[json.loads(s) for s in (root/'events.jsonl').read_bytes().splitlines() if b'stdout_lost' not in s]
    cov=[v for v in log if v['event']=='coverage']; upd=[v for v in log if v['event']=='update']
    check(log[0]['identity']==m['identity'] and log[-1]['event']=='complete' and log[-1]['scores']==e['scores'] and
          log[-1]['digest']==e['files']['pred.npz'] and [r['n'] for r in log if r['event']=='eval']==[30,900,1800,2700,3124]
          and [r['n'] for r in log if r['event']=='placebo']==[1312] and len(cov)==len(history)==4 and not cov[0]['totals']
          and all(all(a[k]==b[k] for k in ('epoch','n','step','order')) for a,b in zip(cov,history)),'Coverage')
    seq={*range(100,1557,100),*[389*i+1 for i in range(4)],*[389*i for i in range(1,5)]}
    check([u['step'] for u in upd]==sorted(seq),'Update sequence')
    for u in upd:
        t=u['step']; r=t/1556.; lr=.00075*min(1.,r/.08)*(.55+.45*math.cos(math.pi*max(0.,r-.08)/.92))
        check(len(u['objective'])==8 and np.isfinite(u['objective']).all() and abs(lr-u['lr'])<1.e-12 and
              u['epoch']==(t-1)//389+1 and u['n']==min(11646,30*((t-1)%389+1)) and
              (t>389 or len(set(u['objective']))==1),'Optimizer or warmup')
    epochs=[]; prev={k:np.zeros(7) for k in ARMS}
    for i,(a,b) in enumerate(zip(cov[1:],history[1:]),1):
        rows={}; tot=a['totals']
        for k in ARMS:
            check(len(tot[k])==32 and tot[k][:25]==b['pairs'] and np.isfinite(tot[k]).all(),'Pair ledger')
            v=np.array(tot[k][25:]); diff=v-prev[k]; prev[k]=v
            if k=='original':
                check(not np.any(diff),'Unexpected base intervention');continue
            check(diff[5]==389 and 0<=diff[1]<=389 and 0<=diff[6]<=389,'Gradient coverage')
            rows[k]=dict(zip(['cosine','conflict_rate','relative_correction','dot_before','dot_after','steps','fraction'],
                             (diff/np.array([389]*5+[1,389])).tolist()))
        check(rows['select']['fraction']==rows['permuted']['fraction'] and 0<rows['select']['fraction']<.5 and
              all(rows[k]['fraction']==float(k not in ['pair','project']) for k in ['pair','project','aligned','joint','sham']),
              'Matched training masks')
        epochs.append(rows)
    probes={str(r['step']):r['stats'] for r in log if r['event']=='probe'}
    check(list(probes)==['1','390','584','1200'] and probes['390']==read(root/'gradients.json') and
          probes['584']==read(root/'alignment.json') and all(set(v)==set(ARMS) for v in probes.values()),'Probes')
    check(all(d==dict(active=False,loss=upd[0]['objective'][0]) for d in probes['1'].values()),'Warmup')
    for t in ('390','584','1200'):
        q=probes[t];check(q['original']['max_error']<1.e-5,'Reference')
        for k in ARMS[1:]:
            d=q[k];check(d['terminal']==0. and np.isfinite(list(d.values())).all() and
                         (d['pair_grad']>0)==(k not in NO_PAIR) and (t!='390' or d['coupling']==0.) and
                         (d['applied_norm']>0)==(k in PROTECTED and d['conflict']==1.),'Gradient path')
    return m,e,extra,epochs,probes


def marginal(en,states):
    return np.stack([np.logaddexp.reduce(en[...,s==1],axis=-1)-np.logaddexp.reduce(en[...,s==0],axis=-1)
                     for s in states.T],-1)


def replay(v,j,u,cal,states,prior,off,mean):
    check(v.shape==(3124,2,25) and j.shape==(3124,2,6) and u.shape==(3124,2,16) and cal.shape==(1312,2,6)
          and np.isfinite(v).all() and np.isfinite(u).all() and np.max(abs(j))<=.5 and np.max(abs(cal))<=.5,'J data')
    s=states.astype(float)-np.asarray(prior[:4]); b=np.column_stack([s[:,x]*s[:,y] for x,y in PAIRS])
    avg=cal.mean(0,dtype=float); raw=u.astype(float)
    err=[]
    for target,en in [(off,raw),(mean,raw+avg@b.T),(v[:,:,:4],raw+j@b.T)]:
        ref=marginal(en,states); np.testing.assert_allclose(target,ref,rtol=1.e-6,atol=1.e-5)
        err.append(float(np.abs(ref-target).max()))
    return dict(replay_max=err,calibration_mean=avg.tolist(),mean_abs=np.mean(abs(j),axis=(0,1)).tolist(),
                std=np.std(j.astype(float),axis=0).tolist(),saturated=float(np.mean(abs(j)>.49)))


def explain(v,y,z,cut):
    p=.75*dec.sigmoid(v[:,0,4:])+.25*dec.sigmoid(v[:,1,dec.PI[4:]])
    rows=[]
    for j in range(9,21):
        use=y[:,OWNER[j]]==(j<15)
        rows.append(ap(y[use,j+4],p[use,j]))
    hit=z[:,16]>=cut[16]; target=y[:,16]
    return dict(support=float(np.mean(rows[:6])),restriction=float(np.mean(rows[6:])),
                rare16=[int((hit&target).sum()),int((hit&~target).sum())])


def verify(data,root):
    _,meta,y,g,n=cond.load(data,'outer');tau=np.array(meta['tau']);cut=dec.logit(tau)
    m,end,extra,epochs,probes=protocol(data,root,y,n,tau)
    _,_,cy,cg,cn=cond.load(data,'cal');check(len(set(g))==1941 and not set(cg)&set(g),'Prefix overlap')
    live={};ctrl={};details={};jstats={};states=((np.arange(16)[:,None]>>np.arange(4))&1)
    with np.load(root/'pred.npz',allow_pickle=False) as d:
        for k,ref in [('names',n),('y',y),('tau',tau),('states',states)]:np.testing.assert_array_equal(d[k],ref)
        names=d['cal_names'];check(len(set(names))==len(names)==1312 and set(names)==set(cn),'Calibration names')
        np.testing.assert_array_equal(d['cal_y'][names.argsort()],cy[cn.argsort()])
        for i,k in enumerate(['paired_native','paired_flip']):np.testing.assert_array_equal(d['original_views'][:,i],extra[k])
        for k in ARMS:
            def item(s):return d[k+'_'+s]
            v=item('views');w=item('edges');cal=item('cal_views');j=item('j')
            check(cal.shape==(1312,2,25) and np.isfinite(cal).all() and w.shape==(4,21) and np.count_nonzero(w)==21 and
                  np.array_equal(abs(w).argmax(0),OWNER) and (w.sum(0)[:15]>0).all() and (w.sum(0)[15:]<0).all(),'Roles')
            check((not np.any(j))==(k in NO_PAIR),'Inactive energy')
            jstats[k]=replay(v,j,item('unary'),item('cal_j'),states,m['prior'],item('off'),item('mean'))
            spec=dict(prior=m['prior'],groups=m['groups'],mirror=.25,tau=m['tau'],reflect=dec.PI.tolist(),edges=w.tolist())
            def decode(q):return axis.read(q[:,0],q[:,1],spec)
            z=live[k]=decode(v); check(count(y,z>=cut)==end['scores'][k],'F1 replay')
            details[k]=explain(v,y,z,cut);ctrl[k]={}
            modes=['off','mean']
            if k in ACTIVE:
                addr=item('changed');check(addr.shape==(3124,2,4) and addr.dtype==np.uint8 and addr.max()<=96,'Address count')
                jstats[k]['changed']=(.75*addr[:,0]+.25*addr[:,1,[0,1,3,2]]).mean(0).tolist()
                modes+=['static','misroute','no_visual','no_cond']
            for mode in modes:
                a=item(mode);check(a.shape==(3124,2,4) and np.isfinite(a).all(),'Control outputs')
                other=v.copy();other[:,:,:4]=a;alt=decode(other)
                ctrl[k][mode]=compare(z,alt,y,tau)
                if k in NO_PAIR and mode in ('off','mean'):np.testing.assert_array_equal(alt,z)
    base=live['original']; b=base>=cut
    check(count(y,b)==read(data/'ci29_ci33fine01/joint_replay.json')['f1'],'Reference drift')
    result=score(base,live,y,g,tau,4000);gates={};contrasts={};ledger={}
    quiet=~y[:,13:].reshape(-1,2,2,3).any((1,3))
    for k,z in live.items():
        l=ledger[k]=error_ledger(y,base,z,cut)
        d=(fixed_volume(z,b)&y).astype(int)-(b&y).astype(int)
        l['silent_tp']=int(d[:,2:4][quiet].sum());l['marked_tp']=int(d[:,2:4][~quiet].sum());l['by_label']=d.sum(0).tolist()
        check([int(d[:,:4].sum()),int(d[:,4:].sum())]==result['scores'][k]['equal_tp'],'Quota drift')
    for k,ctl in [('joint','sham'),('select','permuted')]:
        comp=contrasts[k]={}
        for c in ['original','pair','project','aligned',ctl]+(['joint'] if k=='select' else []):
            comp[c]=dict(test_delta(y,live[k],b,live[c],g),fixed_p=paired_p(y,live[k]>=cut,live[c]>=cut,g),
                         against=compare(live[k],live[c],y,tau))
        s=result['scores'][k];l=ledger[k];q=comp[ctl]
        gates[k]=dict(action=s['f1'][0]>=.757 and s['equal_tp'][0]>=10 and s['delta_ci'][0][0]>0,
                      reason=s['f1'][2]>=.5055 and s['equal_tp'][1]>=1,ordering=min(s['decomposition']['rank'])>0,
                      groups=l['silent_tp']>=4 and l['marked_tp']>=0,matched=q['tp']>=5 and q['p']<.025,
                      dynamic=ctrl[k]['mean']['equal_tp'][0]>=4)
    result.update(n=len(y),groups=len(set(g)),identity=m['identity'],receipt=audit.sha(root/'COMPLETE.json'),
                  verifier=audit.sha(Path(__file__)),independent_test=False,epochs=epochs,probes=probes,
                  controls=ctrl,couplings=jstats,conditional=details,ledger=ledger,contrasts=contrasts,gates=gates,
                  admit=[k for k,v in gates.items() if all(v.values())],
                  scope='Single-seed train-side screen. No tuning of deployment thresholds or pooling of heads. '
                        'The signed terms are model interventions, not claims about scene causality.')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--name',default='ci29_ci33jec01');args=parser.parse_args();root=args.data/args.name
    result=verify(args.data,root);audit.save(root/'verified.json',result);print(result['identity'],result['admit'])
