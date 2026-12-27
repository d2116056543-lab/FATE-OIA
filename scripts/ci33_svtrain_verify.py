"""Locked four-epoch SVCC training trial. No selection on the development set."""
import json
import math
from pathlib import Path
import numpy as np
from ci33_pils_verify import (PARENT, OWNER, read, digest, check, archive, axis, dec, audit, cond,
                             count, score, grammar, population, error_ledger, compare, fixed_volume,
                             common, explain)
from ci33_jec_verify import ap
from ci33_source_overlap import overlap, sign_test
from ci33_pair_audit import concordance


ID = 'c5e79265e6d62d90d472b18d1a3c6f016283f4507b008b696b201daf1f73d4b3'
ARMS = ['original','visual','wide','sham','source','svcc']
RARE = [9,10,*range(12,19)]  # Absolute output columns, fixed before seeing the six scores.


def journal(events, history, end):
    cov = [r for r in events if r['event']=='coverage']
    updates = [r for r in events if r['event']=='update']
    check(events[0]['identity']==ID and events[-1]['event']=='complete' and events[-1]['scores']==end['scores']
          and events[-1]['digest']==end['files']['pred.npz'] and not any(r['event']=='failed' for r in events)
          and [r['n'] for r in events if r['event']=='eval']==[30,900,1800,2700,3124]
          and len(cov)==len(history)==4 and not cov[0]['totals'] and
          all(all(a[k]==b[k] for k in ('epoch','n','step','order')) for a,b in zip(cov,history)), 'Coverage')
    for a,b in zip(cov[1:],history[1:]):
        check(a['totals']=={k:b['pairs'] for k in ARMS}, 'Task matching changed')
    seq = {*range(100,1557,100),*[389*i+1 for i in range(4)],*[389*i for i in range(1,5)]}
    check([u['step'] for u in updates]==sorted(seq), 'Update sequence')
    for u in updates:
        t = u['step']
        r = t/1556.
        lr = .00075*min(1.,r/.08)*(.55+.45*math.cos(math.pi*max(0.,r-.08)/.92))
        check(len(u['objective'])==len(ARMS) and np.isfinite(u['objective']).all() and abs(lr-u['lr'])<1.e-12 and
              u['epoch']==(t-1)//389+1 and u['n']==min(11646,30*((t-1)%389+1)) and
              (t>389 or len(set(u['objective']))==1), 'Optimizer or warmup')
    probes = [r for r in events if r['event']=='probe']
    check([r['step'] for r in probes]==[1,390,584,1200] and all(set(r['stats'])==set(ARMS) for r in probes), 'Probes')
    for row in probes[1:]:
        d = row['stats']
        check(d['original']['max_error']<1.e-5, 'Parent readout')
        for k in ARMS[1:]:
            s = d[k]
            check(s['budget'] and not s['shortcut'] and s['pairs']==sum(s['per_reason'])>0 and
                  len(s['per_reason'])==21 and s['active']>0 and min(s['kv'],s['pos'],s['bias'])>0 and
                  all(np.isfinite(v).all() for v in s.values()), 'Disconnected or nonfinite '+k)
        for k in ['source','visual']:
            check(all(d[k][q]==d['svcc'][q] for q in ['active','pairs']), 'Different eligible counts')
        check(d['wide']['active']>=d['svcc']['active'] and d['wide']['pairs']==d['svcc']['pairs'], 'Wide contrast')
    return {str(r['step']):r['stats'] for r in probes}


def protocol(data, root, y, names, tau):
    m,e = [read(root/k) for k in ('manifest.json','COMPLETE.json')]
    base,_,extra,history = archive(data/'ci29_ci33fine01',y,names,tau)
    check(m['identity']==e['identity']==ID==digest({k:v for k,v in m.items() if k!='identity'}) and e['exact'] and
          m['arms']==ARMS and [m['fit'],m['outer'],e['steps'],e['n']]==[11646,3124,1556,3124] and
          not m['uses_test'] and not m['feature_cache'] and m['task_init']=='fresh' and
          m['public']==base['frozen'] and all(m[k]==base[k] for k in ['seed','split','tau']), 'Protocol')
    check(m['plan']['parent']==base['plan'] and m['groups']==grammar(population(data,'outer'))[:2] and
          np.array_equal(m['prior'],extra['prior']) and [r['changed'] for r in m['donors']]==[4634,5016,6013,5620]
          and all(r['changed']==r['unconstrained_max'] for r in m['donors']), 'Settings')
    check(all(set(d)==set(ARMS) for d in [m['initial'],m['extended'],e['trained'],e['deployed'],e['scores']])
          and len(set(m['initial'].values()))==1 and len({m['extended'][k] for k in ARMS[1:]})==1 and
          e['trained']['original']==e['deployed']['original']==PARENT and
          m['parameters']=={k:1108777+(0 if k=='original' else 2709) for k in ARMS} and
          len(set(e['trained'].values()))==len(set(e['deployed'].values()))==len(ARMS), 'Heads or initialization')
    check({'ci33_svcc.py','ci33_svcc_trial.py','ci33_mjs_trial.py','ci33_witness.py'}<=set(m['source']) and
          all(Path(k).name==k and audit.sha(Path(__file__).parent/k)==v for k,v in m['source'].items()), 'Source')
    check(set(e['files'])=={'pred.npz','gradients.json','alignment.json'} and not list(root.glob('*.part')) and
          all(audit.sha(root/k)==v for k,v in e['files'].items()) and audit.sha(root/'last.pth')==e['checkpoint'], 'Files')
    events = [json.loads(s) for s in (root/'events.jsonl').read_bytes().splitlines() if b'stdout_lost' not in s]
    probes = journal(events,history,e)
    check(probes['390']==read(root/'gradients.json') and probes['584']==read(root/'alignment.json'), 'Probe receipts')
    return m,e,extra,probes


def visual_scores(pair, addr, y):
    check(pair.shape==addr.shape==(len(y),2,21) and np.isfinite(pair).all() and
          addr.dtype==np.uint8 and addr.max()<=48, 'Visual probe geometry')
    v = .75*pair[:,0]+.25*pair[:,1,dec.SIDE]
    aps = [ap(y[:,i+4],v[:,i]) for i in range(21)]
    return dict(per_label=aps, mean=float(np.mean(aps)), rare=float(np.mean([aps[i-4] for i in RARE])),
                mean_overlap=float(addr.mean()), per_label_overlap=addr.mean((0,1)).tolist())


def comparisons(y,g,values,min_count=5):
    """Across-image reversals cancel any label intercept or image-wide score shift."""
    ids=np.asarray(OWNER); polar=np.arange(21)<15
    target=y[:,4:]; pieces=[]
    for j in range(21):
        group=ids==ids[j]
        code=100*y[:,ids[j]].astype(int)+10*target[:,group&polar].sum(1)+target[:,group&~polar].sum(1)
        for k in np.flatnonzero(group & (polar==polar[j]) & (np.arange(21)>j)):
            mask=target[:,j]!=target[:,k]
            for c in np.unique(code[mask]):
                use=mask&(code==c)
                pos=int(target[use,j].sum());neg=int(use.sum())-pos
                if min(pos,neg)<min_count:continue
                outcomes={name:concordance(v[:,j]-v[:,k],target[:,j],g,use) for name,v in values.items()}
                nums={s['pairs'] for s in outcomes.values()}
                check(len(nums)==1,'Different samples')
                n=nums.pop()
                if n:
                    pieces.append(dict(labels=[j+4,int(k+4)],code=int(c),n=n,positives=pos,negatives=neg,
                                       rates={name:s['rate'] for name,s in outcomes.items()}))
    check(bool(pieces),'No matched pairs')
    summary={}
    for name in values:
        rows={}
        for p in pieces:
            tag='%d:%d'%tuple(p['labels'])
            rows.setdefault(tag,[]).append((p['rates'][name],p['n']))
        means={}
        for tag,items in rows.items():
            rates,weights=zip(*items)
            means[tag]=float(np.average(rates,weights=weights))
        summary[name]=dict(macro=float(np.mean(list(means.values()))),by_pair=means)
    return dict(scores=summary,buckets=pieces,eligible_labels=sorted({i for r in pieces for i in r['labels']}),
                scope='Post-design diagnosis only, not a gate. Match action bit, support and restriction counts; '
                      'compare only cross-prefix, opposite reports within a same-polarity pair. Min 5 each side. '
                      'Weight by eligible pair count within label pair, then average label pairs. Pairs share images.')


def controls(data,root,y,names,tau,m,end,extra):
    live, local, probes, paths, results, pairs = {},{},{},{},{},{}
    cut = dec.logit(tau)
    with np.load(root/'pred.npz',allow_pickle=False) as d:
        for k,r in [('names',names),('y',y),('tau',tau)]:np.testing.assert_array_equal(d[k],r)
        for i,k in enumerate(['paired_native','paired_flip']):
            np.testing.assert_array_equal(d['original_views'][:,i],extra[k])
        for k in ARMS:
            v,w=d[k+'_views'],d[k+'_edges']
            check(v.shape==(3124,2,25) and np.isfinite(v).all() and w.shape==(4,21) and np.isfinite(w).all()
                  and np.count_nonzero(w)==21 and np.array_equal(abs(w).argmax(0),OWNER) and
                  (w.sum(0)[:15]>0).all() and (w.sum(0)[15:]<0).all(), 'Polarity or views')
            spec=dict(prior=m['prior'],groups=m['groups'],mirror=.25,tau=m['tau'],reflect=dec.PI.tolist(),edges=w.tolist())
            z=live[k]=axis.read(v[:,0],v[:,1],spec)
            check(count(y,z>=cut)==end['scores'][k], 'F1 replay '+k)
            local[k]=explain(v,y,z,cut)
            pairs[k+'_local']=dec.signed_readout(v[:,0],v[:,1],w,m['prior'],mode='mirror_only')[:,4:]
            pairs[k+'_deployed']=z[:,4:]
            if k!='original':
                pair=d[k+'_visual']
                probes[k]=visual_scores(pair,d[k+'_overlap'],y)
                pairs[k+'_visual']=.75*pair[:,0].astype(float)+.25*pair[:,1,dec.SIDE].astype(float)
            if k not in ('original','svcc'):continue
            paths[k]={};results[k]={}
            for mode in ('static','field','misroute'):
                u=d[k+'_'+mode]
                check(u.shape==(len(y),2,25 if mode=='field' else 4) and np.isfinite(u).all(), 'Intervention geometry')
                other=v.copy()
                other[:,:,:4]=u[:,:,:4]
                alt=paths[k][mode]=axis.read(other[:,0],other[:,1],spec)
                results[k][mode]=compare(z,alt,y,tau)
    check(count(y,live['original']>=cut)==read(data/'ci29_ci33fine01/joint_replay.json')['f1'], 'Anchor drift')
    return live,local,probes,paths,results,pairs


def gate(scores,ledger,tests,local,visual):
    b,t = scores['original'],scores['svcc']
    l = ledger['svcc']
    front = t['front']
    fp = l['side']['restriction']['fp']
    return dict(action=t['f1'][0]>b['f1'][0] and t['equal_tp'][0]>=10 and min(l['by_label'][:4])>=-3
                       and tests['original']['action']['p']<.05,
                reason=t['f1'][2]>=.508 and t['f1'][2]>b['f1'][2] and t['equal_tp'][1]>=8,
                source=all(tests['source'][tag]['tp']>=6 and tests['source'][tag]['p']<.05 for tag in ['action','reason']),
                content=visual['svcc']['mean']-visual['source']['mean']>=.020,
                grouping=all(tests[k]['action']['tp']>=5 for k in ['visual','sham']),
                rare=l['rare_ap']-ledger['original']['rare_ap']>=.015,
                conditional=all(local['svcc'][tag]>=local['original'][tag] for tag in ['support','restriction']),
                side=min(l['silent_tp'],l['marked_tp'])>=0 and fp['after']<=fp['before'],
                front=all(front[tag]['errors_after']<=front[tag]['errors_before']
                          for tag in ['follow_not_stop','vehicle_without_control']),
                common=l['common']['net']>=15,rate=abs(l['rate'])<=.0015)


def verify(data,root):
    _,meta,y,g,names=cond.load(data,'outer')
    tau=np.asarray(meta['tau']);cut=dec.logit(tau)
    m,end,extra,gradients=protocol(data,root,y,names,tau)
    check(len(set(g))==1941 and not set(cond.load(data,'cal')[3])&set(g), 'Prefix overlap')
    live,local,visual,paths,results,pairs=controls(data,root,y,names,tau,m,end,extra)
    base=live['original']; b=base>=cut
    report=score(base,live,y,g,tau,4000)
    quiet=~y[:,13:].reshape(-1,2,2,3).any((1,3))
    ledger,tests={},{}
    tp={k:(fixed_volume(z,b)&y).astype(int) for k,z in live.items()}
    for k,z in live.items():
        change=tp[k]-tp['original']
        s=report['scores'][k]
        check([int(change[:,:4].sum()),int(change[:,4:].sum())]==s['equal_tp'], 'Quota drift')
        ledger[k]=dict(silent_tp=int(change[:,2:4][quiet].sum()),marked_tp=int(change[:,2:4][~quiet].sum()),
                       by_label=change.sum(0).tolist(),side=error_ledger(y,base,z,cut),
                       rate=float((z[:,:4]>=cut[:4]).mean()-b[:,:4].mean()),
                       rare_ap=float(np.mean([ap(y[:,j],z[:,j]) for j in RARE])),
                       common=common(base,paths['original']['static'],paths['original']['field'],z,cut,y))
        if k!='svcc':
            gap=tp['svcc']-tp[k]
            tests[k]=dict(action=sign_test(gap[:,:4].sum(1),g),reason=sign_test(gap[:,4:].sum(1),g))
    paired=overlap(y,g,base,live['svcc'],live['source'],cut)
    check(all(paired['quota'][k]['delta']==tests['source'][k] for k in ['action','reason']), 'Source delta')
    gates=gate(report['scores'],ledger,tests,local,visual)
    report.update(n=len(y),groups=len(set(g)),identity=ID,receipt=audit.sha(root/'COMPLETE.json'),
                  verifier=audit.sha(Path(__file__)),independent_test=False,probes=gradients,donors=m['donors'],
                  controls=results,conditional=local,ledger=ledger,contrasts=tests,visual=visual,overlap=paired,
                  reversals=comparisons(y,g,pairs),
                  gates=gates,admit=['svcc'] if all(gates.values()) else [],rare=RARE,
                  scope='One seed, 4 training-side epochs. 4000 paired prefix resamples; 10000 one-sided sign flips '
                        'of equal-volume hit differences per prefix. Screening only; multiple rounds, no blind claim. '
                        'Visual AP is auxiliary; the deployed graph excludes the probe. Field replaces action logits only.')
    return report
