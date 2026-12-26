"""Recount paired trial predictions. Label-free readout stays separate from this audit."""
from pathlib import Path
import argparse
import json
import numpy as np
import ci30_audit as audit
import ci30_predicate as dec
import ci33_conditional as cond
from ci33_moments import grammar, population, moments
from ci33_strata import same_side
from ci33_verify import score
from ci32_verify import recount


def read(p):return json.loads(p.read_bytes())


def archive(root,y,n,tau):
    m,e=[read(root/k) for k in ('manifest.json','COMPLETE.json')]
    audit.require(m['identity']==e['identity'] and e['exact'] and e['steps']==1556 and e['n']==3124
                  and not m['uses_test'] and not m['feature_cache'] and m['task_init']=='fresh','Trial contract')
    audit.require(not list(root.glob('*.part')) and all(audit.sha(root/k)==s for k,s in e['files'].items()),'Data integrity')
    audit.require(all(audit.sha(Path(__file__).parent/k)==s for k,s in m['source'].items()),'Source integrity')
    log=[json.loads(v) for v in (root/'events.jsonl').read_bytes().splitlines()]
    log=[v for v in log if v['event']!='stdout_lost']
    cov=[v for v in log if v['event']=='coverage']
    audit.require([(v['epoch'],v['step'],v['n']) for v in cov]==[(j,389*j,11646) for j in range(1,5)] and
                  log[-1]['event']=='complete' and log[-1]['digest']==e['files']['pred.npz'] and
                  log[-1]['primary']==e['scores'][m['primary']]['f1'],'Coverage')
    warm=[v for v in log if v['event']=='update' and v['epoch']==1]
    audit.require(warm and all(len(set(v['objective']))==1 for v in warm),'Unequal warmup')
    with np.load(root/'pred.npz',allow_pickle=False) as f:
        audit.require(np.array_equal(f['names'],n) and np.array_equal(f['y'],y) and np.array_equal(f['tau'],tau),'Pairing')
        rows={k:f[k].astype(float) for k in e['scores']}
        extra={k:f[k].astype(float) for k in ('paired_native','paired_flip','prior','edges') if k in f.files}
    base=dec.sigmoid(rows['plain' if extra else 'dual'])>=tau
    for key,z in rows.items():
        audit.require(z.shape==y.shape and np.isfinite(z).all(),'Prediction geometry')
        s=recount(y,base,dec.sigmoid(z)>=tau)
        audit.require(all(s[t]==e['scores'][key][t] for t in ('f1','corrected','harmed')),'Bit ledger '+key)
    return m,rows,extra,cov


def evaluate(data,run):
    x,meta,y,g,n=cond.load(data,'outer');tau=np.array(meta['tau']);obs=cond.observe(x,meta)
    old,prev,_,history=archive(data/'ci29_ci33dual01',y,n,tau)
    root=data/run;m,rows,info,cov=archive(root,y,n,tau)
    audit.require(m['arms']==['fine','plain','wrong','paired'] and m['primary']=='paired' and
                  m['plan']['mirror']==.25 and m['plan']['epochs']==4 and m['plan']['batch']==30 and
                  all(m[k]==old[k] for k in ('seed','split','frozen','tau')) and len(set(m['params'].values()))==1 and
                  [q['order'] for q in history]==[q['order'] for q in cov] and min(cov[-1]['pairs'])>0,'Comparability')
    grad=read(root/'gradients.json')
    for k in m['arms']:
        required=['action_from_witness','action_query','witness_query','interaction','bridge']
        if k!='fine':required+=['contrast_a','contrast_r']
        audit.require(all(0.<grad[k][v]<float('inf') for v in required) and grad[k]['max_error']<1.e-5,'Path failure')
    args=[info[k] for k in ['paired_native','paired_flip','edges','prior']]
    for key,mode in [('paired','no_a'),('paired_both','signed')]:
        z=dec.signed_readout(*args,mode=mode)
        np.testing.assert_allclose(z,rows[key],atol=1.e-5,rtol=0)
    # The original signed_off suppresses both directions. Reconstruct no-da on the SAME head.
    rows.update(dual=prev['dual'],signed=prev['signed'],v0=np.c_[prev['signed_off'][:,:4],prev['signed'][:,4:]])
    raw=dec.signed_readout(*args,mode='mirror_only');q=rows['paired'].copy()
    fit=population(data,'outer');np.testing.assert_allclose((fit.sum(0)+1)/(len(fit)+2),info['prior'],rtol=0,atol=5.e-8)
    for rec in grammar(fit)[:2]:
        js=rec['ids'];u=raw[:,js].clip(-12,12);z,err=moments(rec['prior'],u,5.)
        audit.require(np.isfinite(err),'Projection divergence')
        q[:,js[1:]]=raw[:,js[1:]]+z[:,1:]-u[:,1:]
    rows['paired_axis']=q
    result=score(obs['q'],rows,y,g,tau);stats=result['scores'];candidate=stats['paired']
    margins={k:z[:,2:4]-dec.logit(tau[2:4]) for k,z in rows.items()};margins['parent']=obs['margin'][:,2:4]
    near=same_side(y,g,margins['parent'],margins);contrasts={}
    for k in ['dual','signed','v0','fine','plain','wrong','paired_pooled','paired_no_cond','paired_misroute','paired_no_visual','paired_both']:
        s=score(rows[k],{'paired':rows['paired']},y,g,tau)['scores']['paired']
        contrasts[k]=dict(delta=np.subtract(s['f1'],stats[k]['f1']).tolist(),corrected=s['corrected'],harmed=s['harmed'],
                          equal_tp=s['equal_tp'],rank=s['decomposition']['rank'],ci=s['delta_ci'])
    target=['v0','fine','plain','wrong'];c=candidate['f1'];nearall=near['all']['rates']
    gate=dict(f1=c[0]>=stats['dual']['f1'][0]+.006 and c[2]>=.483627,
              action=all(c[0]>stats[k]['f1'][0] and c[1]>stats[k]['f1'][1] and candidate['mAP'][0]>stats[k]['mAP'][0] for k in target),
              intervals=all(contrasts[k]['ci'][0][0]>0 for k in ('v0','plain','wrong')),
              tp=contrasts['signed']['equal_tp'][0]>=12 and contrasts['dual']['equal_tp'][1]>=15,
              near=nearall['paired']>=.595 and all(near[s]['rates']['paired']>near[s]['rates'][k]
                  for s in ('limit','other','equal') for k in ('v0','plain')),
              location=contrasts['paired_pooled']['delta'][0]>0 and nearall['paired']>nearall['paired_pooled'])
    result.update(n=len(n),groups=len(set(g)),source=m['identity'],controls=contrasts,near=near,gate=gate,
                  next_seed=all(gate.values()),independent_test=False,steps=1556,local_steps=1167,eval_bits=12*y.size,
                  pairs=cov[-1]['pairs'],code=audit.sha(Path(__file__)),prediction=audit.sha(root/'pred.npz'))
    for k,s in stats.items():print(k,np.round(s['f1'],6),np.round(s['mAP'],6),s['equal_tp'],round(nearall[k],5))
    print('Gate',gate);audit.save(root/'verified.json',result)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',required=True,type=Path);ap.add_argument('--run',default='ci29_ci33fine01')
    evaluate(**vars(ap.parse_args()))
