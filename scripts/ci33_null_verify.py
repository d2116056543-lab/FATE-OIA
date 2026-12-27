"""Independent replay of the fixed nine-arm, training-only complement screen."""
import argparse
import json
from pathlib import Path

import numpy as np
import ci30_audit as audit
import ci30_predicate as dec
import ci33_axis as axis
import ci33_conditional as cond
from ci33_full_verify import digest, read
from ci33_moments import SETS, grammar, population
from ci33_witness_verify import archive, score

ARMS = ['global','selected','unread','predicate','wrong','retained','full','condition','mispaired']
PARENT = '7ee7d05f53aeed77cbd99b1bd7ffa22a13bd6014d86368e05a2d62aa54b249b4'
WEIGHT = '0a748ed2db922ad9297da052df107c3c5a873419a5cec670417d3435ecf380b3'
check = audit.require


def protocol(data, root, ref, y, g, tau, extra):
    m,e=[read(root/k) for k in ('manifest.json','COMPLETE.json')]
    p=m['plan']; spec=m['spec']
    check(m['identity']==e['identity']==digest({k:v for k,v in m.items() if k!='identity'}) and
          e['exact'] and m['parent']==ref['identity']==PARENT and m['weights']==e['weights']==WEIGHT and
          m['public']==ref['frozen'] and m['split']==ref['split'] and m['seed']==ref['seed']==282113,
          'Changed frozen parent or split')
    check(m['arms']==ARMS and p['primary']=='predicate' and p['minimum']==.0005 and p['width']==1152 and
          p['rms']==.35 and p['seed']==626543 and p['no_feature_cache'] and not p['uses_test'] and
          p['supervised_fit']==e['fit']==11646 and p['evaluation']==e['n']==len(y)==3124,
          'Wrong condition or screening population')
    check({'ci33_null.py','ci33_null_trial.py','ci33_witness.py','ci33_increment.py'}<=m['source'].keys()
          and all(Path(k).name==k and audit.sha(Path(__file__).parent/k)==v for k,v in m['source'].items()),'Source')
    check(set(e['files'])=={'pred.npz'} and not list(root.glob('*.part')) and
          audit.sha(root/'pred.npz')==e['files']['pred.npz'],'Incomplete transfer')
    if (root/'probe.pth').exists():
        check(audit.sha(root/'probe.pth')==e['checkpoint'],'Changed probes')
    else:
        check(read(root/'remote_hashes.json')==dict(e['files'],**{'probe.pth':e['checkpoint']}),'Remote hash')
    fit=population(data,'outer');cal=cond.load(data,'cal')[3]
    check(not set(g)&set(cal) and len(set(g))==1941 and spec['groups']==grammar(fit)[:2] and
          spec['mirror']==.25 and spec['reflect']==dec.PI.tolist(),'Prior, reflection or overlapping groups')
    for key, expected in [('tau',tau),('prior',extra['prior']),('edges',extra['edges'])]:
        np.testing.assert_array_equal(spec[key],expected)
    logs=[json.loads(s) for s in (root/'events.jsonl').read_bytes().splitlines()]
    logs=[s for s in logs if s['event']!='stdout_lost']
    seq=lambda n:[30,*range(1500,n,1500),n]
    check([s['event'] for s in logs]==['init']+['fit']*len(seq(11646))+['frozen']+['outer']*len(seq(3124))+['complete']
          and logs[0]['identity']==m['identity'] and logs[-1]['scores']==e['scores'] and
          logs[-1]['digest']==e['files']['pred.npz'],'Unexpected log')
    for stage,n in [('fit',11646),('outer',3124)]:
        check([s['n'] for s in logs if s['event']==stage]==seq(n),'Image coverage')
    frozen=next(s for s in logs if s['event']=='frozen')
    check(frozen['n']==11646 and frozen['params']==e['checkpoint'] and
          0<=frozen['valid_donors']<=11646,'Freeze boundary')
    return m,e,frozen['valid_donors']


def decode(d, y, g, n, tau, spec, extra):
    for k,ref in [('names',n),('tau',tau),('y',y)]:np.testing.assert_array_equal(d[k],ref)
    v=d['views'];j=d['donor'];outside=d['outside'];energy=d['energy']
    check(v.shape==(len(y),2,25) and np.isfinite(v).all(),'Image pairs')
    for idx,k in enumerate(('paired_native','paired_flip')):np.testing.assert_array_equal(v[:,idx],extra[k])
    check(j.dtype.kind in 'iu' and j.shape==(len(y),4) and j.min()>=0 and j.max()<len(y) and
          d['valid'].shape==(len(y),) and d['valid'].all() and (g[j]!=g[:,None]).all() and
          (j//30==np.arange(len(y))[:,None]//30).all(),'Non-independent mismatched control')
    check(outside.shape==j.shape and (outside>=0).all() and (outside<=1.00001).all() and
          energy.shape==(len(y),4,3) and np.isfinite(energy).all() and (energy>=0).all(),'Spatial metadata')
    ref=axis.read(v[:,0],v[:,1],spec);rows={};rms={}
    for k in ARMS:
        u=d[k];check(u.shape==j.shape and np.isfinite(u).all(),'Bad correction '+k)
        rows[k]=ref.copy();rows[k][:,:4]+=u
        rms[k]=np.sqrt((u**2).mean(0)).tolist()
    return ref,rows,dict(outside_by_action=outside.mean(0).tolist(),logit_rms=rms,
                         layer_squared_norm=energy.mean(0).tolist())


def verdict(s, contrasts, valid):
    limit=s['baseline']['f1'][0]+.0005
    signal={k:s['scores'][k]['f1'][0]>=limit and s['scores'][k]['equal_tp'][0]>0
            for k in ['global','selected','predicate','condition']}
    def better(key):return contrasts[key]['delta']>0 and contrasts[key]['equal_tp'][0]>0
    owner=signal['predicate'] and all(better('predicate-'+j) for j in ('global','selected','wrong'))
    cross=signal['condition'] and valid==11646 and all(better('condition-'+j) for j in ('global','selected','mispaired'))
    return dict(signal=signal,any_signal=any(signal.values()),predicate=owner,condition=cross,
                allow_controlled_trial=owner or cross,allow_full_training=False)


def verify(data,run):
    root=data/run;_,meta,y,g,n=cond.load(data,'outer');tau=np.asarray(meta['tau'])
    ref,_,extra,_=archive(data/'ci29_ci33fine01',y,n,tau)
    m,e,valid=protocol(data,root,ref,y,g,tau,extra)
    with np.load(root/'pred.npz',allow_pickle=False) as d:
        base,rows,telemetry=decode(d,y,g,n,tau,m['spec'],extra)
    s=score(base,rows,y,g,tau,4000);bits=dec.sigmoid(base)>=tau
    check(s['baseline']['f1']==read(data/'ci29_ci33fine01/joint_replay.json')['f1'],'Reference mismatch')
    check(set(e['scores'])==set(ARMS+['baseline']),'Missing controls')
    for k,r in dict(s['scores'],baseline=s['baseline']).items():
        check(all(e['scores'][k][t]==r[t] for t in ('f1','corrected','harmed','equal_tp')) and
              r['f1'][2:]==s['baseline']['f1'][2:],'Remote mismatch '+k)
    contrasts={};slices={}
    for a,others in [('predicate',['global','selected','wrong','retained','full']),
                     ('condition',['global','selected','mispaired'])]:
        for b in others:
            z=score(rows[b],{a:rows[a]},y,g,tau,4000)['scores'][a]
            contrasts[a+'-'+b]=dict(delta=z['f1'][0]-s['scores'][b]['f1'][0],ci=z['delta_ci'][0],
                                     equal_tp=z['equal_tp'],corrected=z['corrected'],harmed=z['harmed'])
        after=dec.sigmoid(rows[a])>=tau
        for j,ids in enumerate(SETS):
            empty=~y[:,ids[1:]].any(1);good=after[:,j]==y[:,j];old=bits[:,j]==y[:,j]
            for key,mask in [('empty',empty),('reported',~empty)]:
                slices[f'{a}_{j}_{key}']=dict(n=int(mask.sum()),fixed=int((mask&good&~old).sum()),
                                               hurt=int((mask&~good&old).sum()))
    gate=verdict(s,contrasts,valid)
    s.update(contrasts=contrasts,signals=telemetry,gates=gate,diagnostic_slices=slices,valid_fit_donors=valid,
             n=len(n),groups=len(set(g)),identity=m['identity'],independent_test=False,bootstrap_draws=4000,
             verifier=audit.sha(Path(__file__)),receipt=audit.sha(root/'COMPLETE.json'))
    audit.save(root/'verified.json',s)
    for k,r in s['scores'].items():print(k,np.round(r['f1'],6),r['equal_tp'],r['corrected'],r['harmed'])
    print('GATES',gate)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',required=True,type=Path)
    ap.add_argument('--run',default='ci29_ci33null01');verify(**vars(ap.parse_args()))
