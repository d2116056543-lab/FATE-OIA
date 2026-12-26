"""Independent test of the fifth proposal, including matched budget and message controls."""
import argparse
import json
from pathlib import Path
import numpy as np
import ci30_audit as audit
import ci30_predicate as dec
import ci33_axis as axis
import ci33_conditional as cond
from ci33_full_verify import count, digest, read
from ci33_moments import grammar, population
from ci33_pair_audit import compare
from ci33_witness_verify import archive,score

check=audit.require
ARMS=['strata','unverified','add','sham','no_cost','bind']
OWNER=np.array([0]*3+[1]*6+[2]*3+[3]*3+[2]*3+[3]*3)


def decode(d,m,y,n,tau):
    for k,v in [('names',n),('tau',tau),('y',y)]:np.testing.assert_array_equal(d[k],v)
    live=d['bind_views'];delta=d['trace_edges'];amp=d['trace_amplitude']
    check(live.shape==(3124,2,25) and amp.shape==delta.shape==(3124,2,21),'Trace dimensions')
    check(np.isfinite(amp).all() and np.all(amp>=0) and np.all(delta[:,:,:15]>=0) and np.all(delta[:,:,15:]<=0),'Vote sign')
    np.testing.assert_allclose(delta@np.eye(4)[OWNER],d['trace_vote'],atol=2.e-6,rtol=2.e-6)
    np.testing.assert_allclose(d['bind_mute_views'][:,:,:4],d['trace_visual'],atol=1.e-5,rtol=0)
    for key in ('bind_misroute','bind_mute'):
        np.testing.assert_array_equal(d[key+'_views'][:,:,4:],live[:,:,4:])
    results={}
    for k in ARMS+['bind_mute','bind_pooled','bind_misroute']:
        v=d[k+'_views'];e=d[('bind' if k.startswith('bind_') else k)+'_edges']
        check(v.shape==live.shape and np.isfinite(v).all() and np.array_equal(abs(e).argmax(0),OWNER),'Head geometry')
        spec=dict(groups=m['groups'],prior=m['prior'],tau=tau.tolist(),edges=e.tolist(),reflect=dec.PI.tolist(),mirror=.25)
        z=dec.signed_readout(v[:,0],v[:,1],e,m['prior'],mode='no_a')
        np.testing.assert_allclose(z,d[k+'_forward'],atol=1.e-5,rtol=0)
        projected=axis.read(v[:,0],v[:,1],spec)
        # Keep this check independent of the GPU evaluation code's column indexing.
        results[k]=z;results[k+'_kl']=np.c_[z[:,:4],projected[:,4:]]
        if k=='strata':results['strata_both_kl']=projected
    def telemetry(mask):
        t=amp[:,0,:][mask]
        return dict(n=len(t),mean=float(t.mean()),zero=float((t==0).mean()),abs_vote=float(np.abs(delta[:,0,:][mask]).mean()))
    stats={k:telemetry(mask) for k,mask in [('reported',y[:,4:]),('unreported',~y[:,4:])]}
    return results,stats


def thresholds(s,r,contrast):
    a=s['bind'];q=s['strata_both_kl'];same=r['matched']['baseline'];prior=contrast['f1']
    has=lambda tag,measure:r[tag]['scores']['bind'][measure]
    return dict(binding_score=a['f1'][0]>=.7575 and a['f1'][2]>=.493 and a['delta_ci'][0][0]>0 and a['equal_tp'][0]>=12,
                controls=all(a['f1'][0]>s[k]['f1'][0] for k in ('add','sham','no_cost','unverified')),
                empty_rank=has('2_empty','rate')>=.884 and has('3_empty','rate')>=.875,
                empty_errors=has('2_empty','fn')<=178 and has('3_empty','fn')<=112 and
                             has('0_empty','fp')<=395 and has('1_empty','fp')<=368,
                named_errors=has('2_named','fp')<=175 and has('3_named','fp')<=301,
                near=all(same[k]['rates']['bind']>=v for k,v in [('equal_empty',.685),('different',.645),('limit',.645)]),
                strata=all(q['f1'][j]>prior[j] for j in (0,2)) and min(q['equal_tp'])>0 and
                       same['different']['rates']['strata_both_kl']>=same['different']['rates']['previous'])


def verify(data,run):
    x,meta,y,g,n=cond.load(data,'outer');tau=np.asarray(meta['tau']);root=data/run
    old=data/'ci29_ci33fine01';ref,_,q,cov=archive(old,y,n,tau);old_scores=read(old/'joint_replay.json')
    previous=axis.read(q['paired_native'],q['paired_flip'],old_scores['spec'])
    check(old_scores['f1']==count(y,previous>=dec.logit(tau)),'Baseline readout')
    m,e=read(root/'manifest.json'),read(root/'COMPLETE.json')
    check(e['identity']==m['identity']==digest({k:v for k,v in m.items() if k!='identity'}) and e['exact'] and
          m['task_init']=='fresh' and m['public']==ref['frozen'] and not m['uses_test'] and not m['feature_cache'] and
          all(m[k]==ref[k] for k in ('split','seed','tau')) and m['arms']==ARMS and m['primary']=='bind' and
          m['plan']['mirror']==.25 and m['plan']['batch']==30 and e['n']==3124 and e['steps']==1556,'Experiment mismatch')
    check(len({m['initial'][k] for k in ARMS[1:]})==1 and len(set(e['trained'].values()))==len(ARMS),'Arms or init')
    check(set(e['files'])=={'gradients.json','pred.npz'} and not list(root.glob('*.part')) and
          all(audit.sha(root/k)==sha for k,sha in e['files'].items()),'Transfer')
    check(all(audit.sha(Path(__file__).parent/k)==sha for k,sha in m['source'].items()),'Snapshot')
    labels=population(data,'outer');check(m['groups']==grammar(labels)[:2],'Prior leakage')
    np.testing.assert_array_equal(m['prior'],((labels.sum(0)+1)/(len(labels)+2)).astype('float32'))
    logs=[json.loads(s) for s in (root/'events.jsonl').read_bytes().splitlines()]
    logs=[s for s in logs if s['event']!='stdout_lost'];v=[r for r in logs if r['event']=='coverage']
    check(len(v)==4 and all(all(r[t]==b[t] for t in ('epoch','step','n','order')) for r,b in zip(v,cov)) and
          logs[-1]['event']=='complete' and logs[-1]['scores']==e['scores'] and logs[-1]['digest']==e['files']['pred.npz'],'Coverage')
    check(all(len(set(r['objective']))==1 for r in logs if r['event']=='update' and r['epoch']==1),'Warmup drift')
    grad=read(root/'gradients.json')
    for k in ARMS:
        d=grad[k];needed=['query','visual','witness','energy','reason']
        if k!='strata':needed+=['bind_act','bind_pred']
        if k not in ('strata','unverified'):needed+=['proto','gate'];check(d['quiet_blocked'],'Quiet leakage')
        check(d['max_error']<1.e-5 and all(0.<d[j]<float('inf') for j in needed),'Gradient: '+k)
    with np.load(root/'pred.npz',allow_pickle=False) as d: rows,probe=decode(d,m,y,n,tau)
    check(set(rows)==set(e['scores']) and all(count(y,z>=dec.logit(tau))==e['scores'][k] for k,z in rows.items()),'Prediction mismatch')
    results=score(previous,rows,y,g,tau);stats=results['scores']
    inspect={k:rows[k] for k in ARMS+['strata_both_kl','bind_mute','bind_misroute','bind_pooled']}
    paired=compare(y,g,tau,dict(inspect,baseline=cond.observe(x,meta)['q'],run=rows['bind'],previous=previous))
    gates=thresholds(stats,paired,old_scores);cnt=np.array(v[-1]['counts'])
    check(len(cnt)==37 and min(cnt)>0,'Training coverage')
    results.update(groups=len(set(g)),n=len(n),steps=1556,pairing=paired,gates=gates,
                   pass_binding=all(value for k,value in gates.items() if k!='strata'),amp=probe,
                   different_mass_legacy=(cnt[29:33]/cnt[33:]).tolist(),pairs=cnt[:29].tolist(),
                   receipt=audit.sha(root/'COMPLETE.json'),verifier=audit.sha(Path(__file__)),independent_test=False)
    audit.save(root/'verified.json',results)
    for k,s in stats.items():print(k,np.round(s['f1'],6),s['equal_tp'])
    print('GATES',gates,'legacy normalized mass',results['different_mass_legacy'],'AMPLITUDE',probe)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True,type=Path);p.add_argument('--run',default='ci29_ci33binding01')
    verify(**vars(p.parse_args()))
