"""Read-only comparison of semantic matching and decision utility."""
from pathlib import Path
import json
import numpy as np
import ci33_align_verify as previous
from ci33_align_verify import ARMS,read,digest,check,axis,dec,audit,count,cond
from ci33_quartets import plan,validate,contrasts,estimate


def verify(data,root):
    _,meta,y,g,n=cond.load(data,'outer');tau=np.array(meta['tau']);cut=dec.logit(tau)
    base=root.parent/'ci29_ci33align01'
    m,e,extra,_,_=previous.protocol(data,base,n,y,tau)
    st,done=[read(root/k) for k in ('manifest.json','COMPLETE.json')]
    check(st['identity']==done['identity']==digest({k:v for k,v in st.items() if k!='identity'}) and
          st['parent']==m['identity'] and st['checkpoint']==e['checkpoint']==done['checkpoint'] and
          st['parent_pred']==e['files']['pred.npz'] and done['exact'] and st['n']==done['n']==len(y)==3124
          and st['arms']==ARMS and not any(st[k] for k in ('train','uses_test','feature_cache')),'Protocol')
    check(set(m['source'])<=set(st['source']) and all(Path(k).name==k and audit.sha(Path(__file__).parent/k)==v
          for k,v in st['source'].items()),'Source')
    journal=[json.loads(line) for line in (root/'events.jsonl').read_bytes().splitlines()]
    journal=[x for x in journal if x['event']!='stdout_lost']
    check(journal[0]['identity']==st['identity'] and journal[-1]['event']=='complete' and
          journal[-1]['digest']==done['files']['pred.npz']==audit.sha(root/'pred.npz'),'Receipt')
    with np.load(base/'pred.npz',allow_pickle=False) as d,np.load(root/'pred.npz',allow_pickle=False) as alt:
        rows=alt['rows'];validate(rows,y,g);np.testing.assert_array_equal(rows,plan(y,g))
        check(len(rows)==done['quartets']==1003 and np.bincount(rows[:,0]).tolist()==st['counts'],'Units')
        check(all([r['n'] for r in journal if r['event']==k][-1]==num for k,num in
                  [('ordered',3124),('quartets',3124)]),'File coverage')
        live,_=previous.decode(d,m,y,g,n,tau,extra);results={};units={};dd={}
        for arm in ARMS:
            z=live[arm+'_live'];check(count(y,z>=cut)==e['scores'][arm+'_live'],'Score mismatch')
            spec=dict(prior=m['prior'],groups=m['groups'],mirror=.25,reflect=dec.PI.tolist(),
                      tau=m['tau'],edges=d[arm+'_edges'].tolist())
            variants={};out={}
            for mode in ('query','product','both'):
                x=d[arm+'_views'].copy();q=alt[arm+'_'+mode]
                check(q.shape==(3124,2,4) and np.isfinite(q).all(),'Non-finite intervention')
                if mode=='query':np.testing.assert_array_equal(q,d[arm+'_same'])
                x[:,:,:4]=q;variants[mode]=axis.read(x[:,0],x[:,1],spec)
            intervals=audit.bootstrap(y,[z>=cut,*[x>=cut for x in variants.values()]],g,4000)
            for (mode,x),ci in zip(variants.items(),intervals):
                s=audit.evaluate(y,z>=cut,dec.sigmoid(z),x>=cut)
                out[mode]=dict(swapped=count(y,x>=cut),delta=np.subtract(s['f1'],count(y,x>=cut)).tolist(),
                    ci=(-ci[:,::-1]).tolist() if isinstance(ci,np.ndarray) else (-np.asarray(ci)[:,::-1]).tolist(),
                    equal_tp=s['equal_tp'],corrected=s['corrected'],harmed=s['harmed'],
                    action_tp=s['per_label']['equal_tp'][:4],mean_shift=np.mean(abs(x[:,:4]-z[:,:4]),0).tolist())
            results[arm]=out;dd[arm]=contrasts(alt[arm+'_values'],rows)
            units[arm]={str(a):{k:estimate(z0[rows[:,0]==a]) for k,z0 in dd[arm].items()} for a in range(4)}
        vs={k:{str(a):estimate((dd['shared']['joint']-dd[k]['joint'])[rows[:,0]==a]) for a in range(4)}
            for k in ('split','sham','strata')}
    gates=dict(match_positive=[a for a in range(4) if units['shared'][str(a)]['joint']['ci'][0]>0],
               match_beats_sham=[a for a in range(4) if vs['sham'][str(a)]['ci'][0]>0],
               deployment=all(results['shared'][k]['delta'][0]>0 and results['shared'][k]['equal_tp'][0]>0
                              for k in ('both','query')))
    return dict(n=len(y),independent_test=False,identity=st['identity'],quartets=len(rows),unique_images=len(np.unique(rows[:,3:])),
                receipt=audit.sha(root/'COMPLETE.json'),verifier=audit.sha(Path(__file__)),groups=len(set(g)),
                paired=units,contrasts=vs,utility=results,gates=gates,unit='one prefix-disjoint quartet per action; unadjusted CI',
                scope='Ordered deployment on all rows; label-selected crossover on nonempty singletons, never deployed')
