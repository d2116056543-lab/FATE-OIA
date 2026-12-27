"""Archive-only SCVC checks: exact baseline, training mass and fixed-count comparisons."""
from pathlib import Path
import json
import numpy as np
from ci33_increment_verify import donors, OWNER, check, digest, read, archive, score, audit, dec, axis, cond, count
from ci33_moments import SETS, grammar, population

ARMS=['original','write','split','strata','sham','shared']
MODES=['live','static','same','swap','no_kl','no_write']
PARENT='0a748ed2db922ad9297da052df107c3c5a873419a5cec670417d3435ecf380b3'


def protocol(data,root,n,y,tau):
    m,e=[read(root/f) for f in ('manifest.json','COMPLETE.json')]
    base,_,extra,cov=archive(data/'ci29_ci33fine01',y,n,tau)
    check(m['identity']==e['identity']==digest({k:v for k,v in m.items() if k!='identity'}) and e['exact'] and
          m['fit']==11646 and m['outer']==e['n']==len(n)==3124 and e['steps']==1556 and m['arms']==ARMS and
          m['seed']==base['seed']==282113 and m['public']==base['frozen'] and m['split']==base['split'] and
          not m['feature_cache'] and not m['uses_test'] and m['task_init']=='fresh','Training protocol')
    check(m['primary']=='shared' and m['plan']['quotas']==[.45,.35,.20] and m['plan']['pair_seed']==820881 and
          all(m['plan'][k]==v for k,v in base['plan'].items()),'Loss or schedule')
    check(m['initial']['original']==m['initial']['write'] and len({m['initial'][k] for k in ARMS[2:]})==1 and
          e['trained']['original']==PARENT and len(set(e['trained'].values()))==len(ARMS),'Unmatched parameters')
    check(set(e['files'])=={'alignment.json','gradients.json','pred.npz'} and
          all(audit.sha(root/k)==v for k,v in e['files'].items()) and audit.sha(root/'last.pth')==e['checkpoint'],'Files')
    check({'ci33_align.py','ci33_align_trial.py','ci33_increment.py','ci33_witness.py'}<=m['source'].keys() and
          all(Path(k).name==k and audit.sha(Path(__file__).parent/k)==v for k,v in m['source'].items()),'Source')
    check(m['tau']==base['tau'] and m['groups']==grammar(population(data,'outer'))[:2] and
          np.array_equal(m['prior'],extra['prior']),'Prior or thresholds')
    logs=[json.loads(line) for line in (root/'events.jsonl').read_bytes().splitlines()]
    logs=[r for r in logs if r['event']!='stdout_lost']
    check(logs[0]['identity']==e['identity'] and logs[-1]['event']=='complete' and logs[-1]['scores']==e['scores']
          and logs[-1]['digest']==e['files']['pred.npz'],'Log receipt')
    coverage=[r for r in logs if r['event']=='coverage']
    check(len(coverage)==4 and all(all(b[k]==c[k] for k in ['n','epoch','step','order']) for b,c in zip(cov,coverage)),
          'Coverage drift')
    events=[r for r in logs if r['event']=='update']
    expected={*range(100,1557,100),*[389*i+1 for i in range(4)],*[389*i for i in range(1,5)]}
    check(expected=={r['step'] for r in events} and all(len(r['objective'])==len(ARMS) and
          np.isfinite(r['objective']).all() and (r['epoch']!=1 or len(set(r['objective']))==1) for r in events),'Updates')
    for row in coverage[1:]:
        totals=row['totals'];old=np.array(totals['original'])
        check(np.array_equal(old[0],cov[row['epoch']-1]['pairs'][:4]) and np.all(old[0]>=old[1]),'Ambiguous pairs')
        for k in ARMS[3:]:
            np.testing.assert_array_equal(totals[k][5:],totals['shared'][5:])
        check(np.all(np.array(totals['shared'])[8]>0),'No counterfactual pairs')
    stats=coverage[-1]['totals'];z=np.array(stats['original'])
    weights=dict(raw_empty_share=(z[1]/z[0]).tolist(),weighted_empty_share=(z[2]/z[3]).tolist(),
                 weighted_identical_share=(z[4]/z[3]).tolist(),scvc_pairs=stats['shared'][8],buckets=stats['shared'][5:8])
    gradients={}
    for fn in ('gradients.json','alignment.json'):
        v=read(root/fn);check(set(v)==set(ARMS),'Probe arms')
        check(all(x['max_error']<1.e-5 for x in v.values()) and all(v[k]['terminal_gradient']==0. and
              v[k]['shared']>0 and v[k]['action_query']>0 for k in ARMS[1:]),'Readout or gradient')
        check(all(v[k]['cf_norm']>0 and v[k]['donor_l2']>0 for k in ARMS[3:]),'Gradient sensitivity')
        gradients[fn]=v
    return m,e,extra,weights,gradients


def decode(d,m,y,g,n,tau,extra):
    for k,v in [('names',n),('tau',tau),('y',y)]:np.testing.assert_array_equal(d[k],v)
    donors(d,g);rows={};trace={}
    for i,key in enumerate(('paired_native','paired_flip')):np.testing.assert_array_equal(d['original_views'][:,i],extra[key])
    for arm in ARMS:
        v=d[arm+'_views'];w=d[arm+'_edges']
        check(v.shape==(len(n),2,25) and np.isfinite(v).all() and w.shape==(4,21) and np.count_nonzero(w)==21
              and np.array_equal(abs(w).argmax(0),OWNER) and (w.sum(0)[:15]>0).all() and (w.sum(0)[15:]<0).all(),'Head')
        spec=dict(prior=m['prior'],groups=m['groups'],tau=m['tau'],mirror=.25,reflect=dec.PI.tolist(),edges=w.tolist())
        live=axis.read(v[:,0],v[:,1],spec);rows[arm+'_live']=live
        rows[arm+'_no_kl']=dec.signed_readout(v[:,0],v[:,1],w,m['prior'])
        np.testing.assert_array_equal(rows[arm+'_no_kl'][:,:4],live[:,:4])
        no=live.copy();no[:,:4]=dec.combine(v[:,0].astype(float),v[:,1].astype(float));rows[arm+'_no_write']=no
        for mode in ('static','same','swap')+(('drop_visual','drop_condition') if arm in ARMS[3:] else ()):
            k=arm+'_'+mode;q=v.copy();q[:,:,:4]=d[k];rows[k]=axis.read(q[:,0],q[:,1],spec)
            if mode.startswith('drop'):continue
            common=d[k+'_common'];check(common.shape==(len(n),2,4) and common.dtype==np.uint8 and common.max()<=96,'Budget')
            trace[k]=(96-.75*common[:,0]-.25*common[:,1,[0,1,3,2]]).mean(0).tolist()
        if arm in ARMS[3:]:
            diff=d[arm+'_visual']-d[arm+'_alternate']
            check(diff.shape==(len(n),2,4) and np.isfinite(diff).all(),'Visual changes')
            shift=.75*diff[:,0]+.25*diff[:,1,[0,1,3,2]]
            trace[arm+'_visual_changes']=dict(abs=np.abs(shift).mean(0).tolist(),
                signed=(shift*(2*y[:,:4].astype(float)-1)).mean(0).tolist())
    return rows,trace


def slices(base,z,y,tau):
    b=base>=dec.logit(tau);p=z>=dec.logit(tau);out={}
    for a,*ids in SETS:
        empty=~y[:,ids].any(1);good=p[:,a]==y[:,a];before=b[:,a]==y[:,a]
        for label,mask in [('empty',empty),('reported',~empty)]:
            k=int(b[mask,a].sum());truth=y[mask,a];ix=np.argsort(-z[mask,a],kind='stable')[:k]
            out[str(a)+'_'+label]=dict(n=int(mask.sum()),equal_tp=int(truth[ix].sum()-truth[b[mask,a]].sum()),
                corrected=int((mask&~before&good).sum()),harmed=int((mask&before&~good).sum()))
    return out


def verify(data,root):
    _,meta,y,g,n=cond.load(data,'outer');tau=np.asarray(meta['tau']);check(len(set(g))==1941,'Prefixes')
    m,e,extra,weights,grad=protocol(data,root,n,y,tau)
    with np.load(root/'pred.npz',allow_pickle=False) as d:rows,trace=decode(d,m,y,g,n,tau,extra)
    check(set(e['scores'])=={a+'_'+b for a in ARMS for b in MODES} and
          all(count(y,rows[k]>=dec.logit(tau))==v for k,v in e['scores'].items()),'Independent F1')
    check(e['scores']['original_live']==read(data/'ci29_ci33fine01/joint_replay.json')['f1'],'Original changed')
    base=rows['original_live'];r=score(base,{a+'_live':rows[a+'_live'] for a in ARMS},y,g,tau,4000)
    b=base>=dec.logit(tau);controls={};main=r['scores']['shared_live']
    for k,v in rows.items():
        if k.endswith('_live'):continue
        controls[k]=audit.evaluate(y,v>=dec.logit(tau),dec.sigmoid(v),b)
    versus={}
    for k in ('shared_static','shared_same','strata_live','sham_live','split_live','shared_drop_visual','shared_drop_condition'):
        s=score(rows[k],{'a':rows['shared_live']},y,g,tau,4000)['scores']['a']
        versus[k]=dict(delta=np.subtract(main['f1'],count(y,rows[k]>=dec.logit(tau))).tolist(),
                       **{f:s[f] for f in ('corrected','harmed','equal_tp','delta_ci')})
    gates=dict(action=main['f1'][0]>=.7565,rank=main['equal_tp'][0]>=8,
        reason=main['f1'][2]>=.5045 and controls['shared_no_kl']['f1'][2]>=.492 and main['equal_tp'][1]>=-5,
        addresses=min(trace['shared_same'])>=20,
        matched=all(versus[k]['equal_tp'][0]>0 and versus[k]['delta'][0]>0 and
                    main['equal_tp'][0]>r['scores'][k]['equal_tp'][0] for k in ['sham_live','strata_live']),
        dynamic=all(versus[k]['equal_tp'][0]>0 and versus[k]['delta'][0]>0 for k in ['shared_static','shared_same']))
    r.update(gates=gates,admit=all(gates.values()),n=len(n),groups=len(set(g)),independent_test=False,
             identity=m['identity'],trace=trace,mass=weights,gradients=grad,controls=controls,contrasts=versus,
             slices={a:slices(base,rows[a+'_live'],y,tau) for a in ARMS},
             verifier=audit.sha(Path(__file__)),receipt=audit.sha(root/'COMPLETE.json'))
    return r
