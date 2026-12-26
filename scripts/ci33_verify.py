"""Independent paired replay, fixed thresholds, control contrasts and image-level changes."""
import argparse
import json
from pathlib import Path
import numpy as np
import ci30_audit as audit
import ci30_predicate as dec
import ci33_conditional as cond
from ci32_verify import recount,strata,longitudinal
from ci33_identify import rates


def decompose(base,z,y,tau):
    rows=[]
    for j in range(25):
        order=[np.argsort(-p[:,j],kind='stable') for p in (base,z)]
        counts=[int((p[:,j]>=tau[j]).sum()) for p in (base,z)]
        n=int(y[:,j].sum())
        matrix=np.array([[2*y[i[:q],j].sum()/max(1,q+n) for q in counts] for i in order])
        rank=float((matrix[1]-matrix[0]).mean()); rate=float((matrix[:,1]-matrix[:,0]).mean())
        rows.append(dict(label=j,positives=n,counts=counts,rank=rank,rate=rate))
    return dict(classes=rows,**{key:[float(np.mean([q[key] for q in rows[s]])) for s in (slice(4),slice(4,25))]
                                for key in ('rank','rate')})


def score(base,candidates,y,g,tau,reps=4000):
    p=dec.sigmoid(base);before=p>=tau;all_prob={k:dec.sigmoid(z) for k,z in candidates.items()}
    bits={k:v>=tau for k,v in all_prob.items()}
    ref=audit.evaluate(y,before,p,before);result={}
    cis=audit.bootstrap(y,[before,*bits.values()],g,reps)
    for (k,b),ci in zip(bits.items(),cis):
        s=audit.evaluate(y,b,all_prob[k],before)
        independent=recount(y,before,b)
        audit.require(all(s[q]==independent[q] for q in ('corrected','harmed','f1')),'Independent F1 ledger')
        d=decompose(p,all_prob[k],y,tau)
        np.testing.assert_allclose(np.array(d['rank'])+d['rate'],np.subtract(s['f1'],ref['f1'])[::2],rtol=0,atol=1.e-13)
        raw=[(b[:,sl]!=y[:,sl]).sum(1)-(before[:,sl]!=y[:,sl]).sum(1) for sl in (slice(4),slice(4,25))]
        a,r=raw
        s.update(delta_ci=ci,decomposition=d,both_better=int(((a<0)&(r<0)).sum()),both_worse=int(((a>0)&(r>0)).sum()),
                 exact_images=int((b==y).all(1).sum()),side=strata(y,before,b),front=longitudinal(y,before,b))
        result[k]=s
    return dict(baseline=ref,scores=result)


def trial(root,data):
    read=lambda k:json.loads((root/k).read_bytes())
    m=read('manifest.json');e=read('COMPLETE.json');arms=['dual','signed','cross','roll','atom']
    audit.require(m['identity']==e['identity'] and e['exact'] and m['arms']==arms and m['primary']=='atom'
                  and m['task_init']=='fresh' and not m['uses_test'] and not m['feature_cache'] and
                  (m['fit'],m['outer'],m['batch'],m['epochs'],e['steps'],e['n'])==(11646,3124,30,4,1556,3124), 'Protocol')
    audit.require(all(audit.sha(Path(__file__).parent/k)==v for k,v in m['source'].items()),'Source differs')
    audit.require(all(audit.sha(root/k)==v for k,v in e['files'].items()) and not list(root.glob('*.part')),'Missing files')
    logs=[json.loads(v) for v in (root/'events.jsonl').read_bytes().splitlines()]
    # A disconnected console appends a transport notice after the durable event.
    logs=[r for r in logs if r['event']!='stdout_lost']
    coverage={r['epoch']:r for r in logs if r['event']=='coverage'}
    audit.require(logs and logs[-1]['event']=='complete' and logs[-1]['digest']==e['files']['pred.npz'] and
                  logs[-1]['primary']==e['scores']['atom']['f1'] and
                  [r['epoch'] for r in logs if r['event']=='coverage']==[1,2,3,4] and
                  all(r['n']==11646 and r['step']==389*k for k,r in coverage.items()),'Missing training coverage')
    audit.require(all(len(set(r['objective']))==1 for r in logs if r['event']=='update' and r['epoch']==1),'Warmup mismatch')
    for f in ('preflight.json','gradients.json'):
        d=read(f)
        for k in arms:
            audit.require(d[k]['deployment_max_error']<1.e-5 and min(d[k]['a'],d[k]['r'])>0,'Untrained query')
            if k!='dual':audit.require(min(d[k][i] for i in ('action_to_reason','reason_to_action','query_bridge','energy_bridge','gate'))>0,'No bridge')
        audit.require(d['atom']['atom_gain']>0,'Missing atom')
    x,meta,y,g,n=cond.load(data,'outer');tau=np.array(meta['tau']);obs=cond.observe(x,meta)
    with np.load(root/'pred.npz',allow_pickle=False) as a:
        audit.require(np.array_equal(a['names'],n) and np.array_equal(a['tau'],tau) and np.array_equal(a['y'],y),'Pairing drift')
        rows={k:a[k].astype(float) for k in e['scores']}
    audit.require(all(z.shape==y.shape and np.isfinite(z).all() for z in rows.values()),'Nonfinite output')
    for k,v in rows.items():
        c=recount(y,dec.sigmoid(rows['dual'])>=tau,dec.sigmoid(v)>=tau)
        audit.require(all(e['scores'][k][j]==c[j] for j in ['corrected','harmed','f1']),'Remote score differs: '+k)
    selected={k:rows[k] for k in arms}
    result=score(obs['q'],selected,y,g,tau)
    result.update(steps=e['steps'],source=m['identity'],prediction=e['files']['pred.npz'],independent_test=False,
                  n=len(n),groups=len(set(g)),local_steps=e['steps']-389,expected_bits=len(rows)*y.size,
                  contrasts={},promote=[],near=rates(obs['margin'][:,2:4],{k:(z-obs['q'])[:,2:4] for k,z in selected.items()},y,g))
    for a,b in [('signed','dual'),('cross','signed'),('cross','roll'),('atom','cross'),('atom','dual'),('cross','dual'),
                ('atom','atom_no_atom'),('atom','atom_opposite'),('atom','atom_static'),('atom','atom_flat'),
                ('atom_swap','atom_wrong'),('cross_swap','cross_wrong'),('signed','signed_off')]:
        s=score(rows[b],{a:rows[a]},y,g,tau)['scores'][a];r=e['scores'][b]
        result['contrasts'][a+'-'+b]=dict(delta=np.subtract(s['f1'],r['f1']).tolist(),ci=s['delta_ci'],
              equal_tp=s['equal_tp'],corrected=s['corrected'],harmed=s['harmed'],rank=s['decomposition']['rank'])
    def qualifies(d,ci,tp):
        return bool(d[0]>=.0045 and d[1]>0 and d[2]>=.004 and d[3]>=0 and ci[0][0]>0 and tp[0]>=15 and tp[1]>=20)
    for k in ('signed','cross','atom'):
        s=result['scores'][k];q=result['contrasts'][k+'-dual'];diff=np.subtract(s['f1'],result['baseline']['f1'])
        if qualifies(diff,s['delta_ci'],s['equal_tp']) and qualifies(q['delta'],q['ci'],q['equal_tp']):
            result['promote'].append(k)
    for k,z in result['scores'].items():print(k,np.round(z['f1'],7),z['equal_tp'],z['corrected'],z['harmed'])
    print('screen progression',result['promote'])
    audit.save(root/'verified.json',result)


def axis(data,split,root):
    x,m,y,g,n=cond.load(data,split);obs=cond.observe(x,m);tau=np.asarray(m['tau'])
    r=json.loads((root/'report.json').read_bytes())
    audit.require(audit.sha(root/'pred.npz')==r['replay']['sha'] and audit.sha(root/'decoder.json')==r['decoder'],'Identity')
    with np.load(root/'pred.npz',allow_pickle=False) as a:
        audit.require(np.array_equal(a['names'],n) and np.array_equal(a['y'],y) and np.array_equal(a['tau'],tau),'Cohort')
        z=a['z'];bits=a['pred']
    audit.require(np.array_equal(z>=dec.logit(tau),bits),'Threshold mismatch')
    report=score(obs['q'],{'joint':z},y,g,tau)
    joint=report['scores']['joint']; audit.require(joint['f1']==r['scores']['joint']['f1'],'Main score mismatch')
    increase=np.subtract(joint['per_label']['f1'],report['baseline']['per_label']['f1'])[4:]
    top=[5,6,8];score_excluding=np.delete(increase,top).mean()
    report.update(focus_labels=top,remaining18_mean_delta=float(score_excluding),n=len(n),
                  fixed_bits=int(y.size),protected_action_bits=4*len(n),held_out_robustness=False)
    audit.save(root/'sensitivity.json',report)
    print('split',split,'rank',joint['decomposition']['rank'],'volume',joint['decomposition']['rate'],'rest',score_excluding)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--split',choices=['outer','development','trial'],required=True);a=ap.parse_args()
    if a.split=='trial':trial(a.root,a.data)
    else:axis(a.data,a.split,a.root)
