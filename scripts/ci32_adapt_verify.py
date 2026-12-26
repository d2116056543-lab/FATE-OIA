"""Independent checks for the one-epoch, pilot-only predicate shaping trial."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import ci30_audit as audit
from ci30_audit import require, sha
from ci30_predicate import sigmoid, signed_readout, logit
from ci32_verify import decisions, recount, strata, longitudinal
from ci32_challenge import pair_stats


def projections(report):
    expected=['cos','retention','relative_norm','relative_dot','task_norm','predicate_norm']
    require(report['keys']==expected and set(report['rows'])=={'real','displaced'},'Gradient fields')
    stats={}
    for k,rows in report['rows'].items():
        a=np.asarray(rows,float)
        require(a.shape==(389,6) and np.isfinite(a).all() and np.all(a[:,4:]>0),'Missing gradient')
        cos,ret,scale,dot,task,aux=a.T
        require((np.abs(cos)<1.00001).all(),'Not cosines')
        projected=np.sqrt(np.maximum(0.,1.-np.minimum(0.,cos)**2))
        ratio=np.minimum(.25,projected*aux/task)
        np.testing.assert_allclose(ret,projected,rtol=0,atol=5.e-6)
        np.testing.assert_allclose(scale,ratio,rtol=0,atol=5.e-6)
        np.testing.assert_allclose(dot,ratio*np.maximum(0.,cos),rtol=0,atol=5.e-6)
        values=dict(zip(expected,a.mean(0).tolist()),conflict=float((cos<0).mean()),tiny=float((ret<.05).mean()))
        for key,v in values.items(): np.testing.assert_allclose(v,report['means'][k][key],rtol=0,atol=1e-12)
        stats[k]=values
    return stats


def gates(scores,stats,near,ious):
    real=scores['real']; controls=('baseline','plain','displaced')
    r=real['per_label']; fixed=sum(r['corrected'][2:4]); harmed=sum(r['harmed'][2:4])
    checks=dict(nonzero_projection=stats['real']['tiny']<=.90,cos=stats['real']['cos']>=-.35,
                amin=real['mAP'][0]>=scores['plain']['mAP'][0]-.002,
                reference=ious['real']>ious['baseline'],turn_net=fixed>harmed,
                preserve_macro=all(real['f1'][j]>=scores['baseline']['f1'][j] for j in [0,2]))
    for k in controls[1:]:
        checks['act_vs_'+k]=real['f1'][0]>scores[k]['f1'][0]
        checks['map_vs_'+k]=real['mAP'][0]>scores[k]['mAP'][0]
        checks['tp_vs_'+k]=real['equal_tp'][0]>scores[k]['equal_tp'][0]
        checks['near_vs_'+k]=near['joint']['real']>near['joint'][k]
    return dict(checks=checks,advance=all(checks.values()),turn_fixed=fixed,turn_harmed=harmed)


def verify(root,ref,scores_only=False):
    read=lambda f:json.loads((root/f).read_bytes())
    m,end=map(read,('manifest.json','COMPLETE.json'))
    identity=hashlib.sha256(json.dumps({k:v for k,v in m.items() if k!='identity'},sort_keys=True).encode()).hexdigest()
    require(m['identity']==end['identity']==identity and end['exact'] and end['merge_checked_first_batch'],'Wrong run')
    require(m['mode']=='pilot' and m['single_model'] and not m['test'] and not m['feature_cache'] and m['primary']=='real'
            and m['parent']==audit.PILOT and m['mirror']==.25 and m['train_n']==11646 and m['outer_n']==end['n']==3124,
            'Not a matched pilot')
    require(m['reference']=='69e6d28311d00a5891deefd282b5610dbeb6f0bc8c248217d5e02e75ee60fefb' and
            m['epochs']==1 and m['steps']==end['steps']==389 and m['adapter_parameters']==73728 and
            m['blocks']==[9,10,11] and m['rank']==8 and m['alpha']==16. and m['gradient_cap']==.25 and
            m['batch']==30 and m['seed']==282113 and m['lr']==.000075,'Protocol drift')
    for k in ('edits.npz','projection.json'): require(sha(root/k)==end['files'][k],'Ledger drift: '+k)
    reference=ref/'outer.npz'
    require(sha(reference)=='2c63063d2d45642fd87c355ee2d7f084bbc89e097497fb6bf98e0737c38041ae','Anchor changed')
    with np.load(reference,allow_pickle=False) as a:
        names,y,groups,tau=a['names'],a['y'].astype(bool),a['group'],a['tau']
        base=signed_readout(a['z'],a['flip'],m['edges'],m['prior'])
    require(len(set(names))==len(y)==3124 and len(set(groups))==1941 and np.array_equal(m['tau'],tau),'Wrong labels')
    before=sigmoid(base)>=tau
    with np.load(root/'edits.npz',allow_pickle=False) as packed:
        require(set(packed.files)==set(end['scores'])=={'real','plain','displaced','baseline'},'Missing controls')
        arms={k:decisions(packed[k],before) for k in packed.files}
    require(np.array_equal(arms['baseline'],before),'Anchor changed')
    if scores_only:
        require(sha(root/'pred.npz')==end['files']['pred.npz'] and sha(root/'adapter.pth')==end['files']['adapter.pth'],
                'Remote files changed')
        with np.load(root/'pred.npz',allow_pickle=False) as data:
            for k,v in dict(y=y,tau=tau,names=names,baseline=base).items(): np.testing.assert_array_equal(data[k],v)
            for k,b in arms.items():
                prob=sigmoid(data[k]); np.testing.assert_array_equal(prob>=tau,b)
                for key,value in audit.evaluate(y,b,prob,before).items():
                    require(value==end['scores'][k][key],'Score mismatch: '+k+'/'+key)
            near=pair_stats(base[:,2:4]-logit(tau[2:4]),y[:,2:4],groups,{k:data[k][:,2:4]-base[:,2:4] for k in arms})
            require(near==end['near'],'Near pairs drift')
        audit.save(root/'score_audit.json',dict(verified=identity,files=end['files'],n=len(y),near=near))
        print('CHECKED',sha(root/'score_audit.json'));return
    for k,h in m['source'].items(): require(sha(Path(__file__).with_name(k))==h,'Code changed: '+k)
    a=read('score_audit.json')
    require(a['verified']==identity and a['files']==end['files'] and a['near']==end['near'] and a['near']['n']==3019,'Score proof')
    parent=json.loads((ref.parent/'ci29_single_pilot02'/'manifest.json').read_bytes())
    require(m['frozen']==parent['head_state'] and all(parent[k]==m[k] for k in ['edges','prior','tau','public']),'Parent mismatch')
    ev=[json.loads(t) for t in (root/'events.jsonl').read_bytes().splitlines()]
    require([(e['n'],e['refs'],e['steps']) for e in ev if e['event']=='coverage']==[(11646,4446,389)] and
            [e['n'] for e in ev if e['event']=='spatial']==[487] and
            [e['proof'] for e in ev if e['event']=='complete']==[end['files']['edits.npz']],'Incomplete training')
    out={};ious={}; comparisons={}
    for k,b in arms.items():
        r=recount(y,before,b); expected=end['scores'][k]
        for key in ('f1','corrected','harmed'): np.testing.assert_allclose(r[key],expected[key],rtol=0,atol=1.e-13)
        for key,v in r['per_label'].items(): np.testing.assert_allclose(v,expected['per_label'][key],rtol=0,atol=1.e-13)
        if k!='real':
            interval=audit.bootstrap(y,[b,arms['real']],groups,4000)[0]
            np.testing.assert_allclose(interval,expected['real_minus_control_ci'],rtol=0,atol=1.e-13)
            comparisons[k]=recount(y,b,arms['real'])
        s=end['spatial'][k]; u=np.asarray(s['union']); t=np.asarray(s['intersection'])
        require(len(t)==5 and (u>0).all() and (t<=u).all(),'Invalid probe')
        np.testing.assert_allclose(t/u,s['iou'],rtol=0,atol=1.e-13)
        ious[k]=float(np.mean(t/u))
        out[k]=dict(**r,turns=strata(y,before,b),stops=longitudinal(y,before,b))
        print(k,np.round(r['f1'],6),r['corrected'],r['harmed'],ious[k])
    stats=projections(read('projection.json')); decision=gates(end['scores'],stats,end['near'],ious)
    print('gates',decision)
    audit.save(root/'recount.json',dict(verified=identity,arms=out,projections=stats,mean_iou=ious,
               gates=decision,versus= comparisons,groups=1941,n=len(y)))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for k in ('root','ref'): ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--scores-only',action='store_true')
    verify(**vars(ap.parse_args()))
