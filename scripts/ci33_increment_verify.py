"""Paired, fixed fourth epoch CQI screening audit. No training or model selection here."""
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
from ci33_witness_verify import archive, score

ARMS = ['original', 'anchor', 'literal', 'other_action', 'increment']
MODES = ('static', 'same', 'swap')
OWNER = [0]*3+[1]*6+[2]*3+[3]*3+[2]*3+[3]*3
check = audit.require


def donors(d, g):
    j = d['donor']
    check(j.shape == (len(g), 4) and j.dtype.kind in 'iu' and j.min() >= 0 and j.max() < len(g), 'Donor index')
    check(np.all(j//30 == np.arange(len(g))[:, None]//30) and np.all(g[j] != g[:, None]), 'Invalid donor group')
    np.testing.assert_array_equal(d['donor_flip'], j[:, [0,1,3,2]])


def decode(d, m, y, g, n, tau):
    for k, v in [('names', n), ('tau', tau), ('y', y)]:
        np.testing.assert_array_equal(d[k], v)
    donors(d, g)
    rows, trace = {}, {}
    for arm in ARMS:
        v, edges = d[arm+'_views'], d[arm+'_edges']
        check(v.shape == (len(y), 2, 25) and np.isfinite(v).all(), 'Views')
        check(edges.shape == (4,21) and np.isfinite(edges).all() and np.count_nonzero(edges)==21 and
              np.array_equal(np.abs(edges).argmax(0),OWNER) and (edges.sum(0)[:15]>0).all() and
              (edges.sum(0)[15:]<0).all(), 'Owner or edge sign')
        cfg = dict(tau=tau.tolist(), prior=m['prior'], groups=m['groups'], mirror=.25,
                   reflect=dec.PI.tolist(), edges=edges.tolist())
        if arm != 'original':
            a = d[arm+'_gate']
            check(a.shape == (4,) and ((a>0)&(a<.5)).all(), 'Invalid gate')
            trace[arm+'_gate'] = a.tolist()
        rows[arm+'_no_kl'] = dec.signed_readout(v[:,0], v[:,1], edges, m['prior'])
        rows[arm+'_live'] = axis.read(v[:,0],v[:,1],cfg)
        np.testing.assert_array_equal(rows[arm+'_no_kl'][:,:4], rows[arm+'_live'][:,:4])
        for mode in MODES:
            k = arm+'_'+mode
            other = d[k]; common, tv, cosine = [d[k+'_'+s] for s in ('common','tv','cos')]
            check(all(b.shape==(len(y),2,4) and np.isfinite(b).all() for b in (common,tv,cosine,other)), 'Bad path')
            check(common.dtype == np.uint8 and common.max()<=96 and tv.min()>=0 and tv.max()<=1.001
                  and np.abs(cosine).max()<=1.001, 'Invalid overlap')
            q = v.copy(); q[:,:,:4] = other
            rows[k] = axis.read(q[:,0],q[:,1],cfg)
            def aligned(x):
                return (.75*x[:,0].astype(float)+.25*x[:,1,[0,1,3,2]].astype(float)).mean(0).tolist()
            trace[k] = dict(positions_replaced=aligned(96-common), tv=aligned(tv), cosine=aligned(cosine),
                            abs_action_logit=aligned(abs(v[:,:,:4]-other)))
    return rows, trace


def gates(scores, vs_anchor):
    a = lambda k:scores[k]['f1'][0]
    main = a('increment_live')
    return dict(action=main-a('original_live')>=.002, anchor=main>a('anchor_live'),
                wrong_control=main>a('other_action_live'), rank=scores['increment_live']['equal_tp'][0]>0
                and vs_anchor['equal_tp'][0]>0, reason=scores['increment_no_kl']['f1'][2]>=.4915,
                static=main-a('increment_static')>=.002, same_action=main-a('increment_same')>=.002,
                swap=a('increment_static')-a('increment_swap')<=.010)


def protocol(data, root, y, n, tau):
    parent = data/'ci29_ci33fine01'
    ref, _, _, history = archive(parent, y, n, tau)
    m, e = [read(root/k) for k in ('manifest.json','COMPLETE.json')]
    check(m['identity']==e['identity']==digest({k:v for k,v in m.items() if k!='identity'}) and e['exact'] and
          (m['fit'],m['outer'],e['n'],e['steps'])==(11646,3124,3124,1556) and m['arms']==ARMS and
          m['primary']=='increment' and not m['uses_test'] and not m['feature_cache'] and m['task_init']=='fresh'
          and m['public']==ref['frozen'] and all(m[k]==ref[k] for k in ('tau','split','seed')), 'Cohort')
    check(all(m['plan'][k]==v for k,v in dict(ref['plan'],ema=.05,max_gate=.5,utility=.25,relative=.05).items()), 'Recipe')
    check(len({m['initial'][k] for k in ARMS[1:]})==1 and len(set(e['trained'].values()))==5 and
          all(m['params'][k]==1108777+4*(k!='original') for k in ARMS), 'Init or size')
    check(set(e['files'])=={'gradients.json','pred.npz'} and not list(root.glob('*.part')) and
          all(audit.sha(root/k)==h for k,h in e['files'].items()), 'Transfer')
    if (root/'last.pth').exists():
        check(audit.sha(root/'last.pth')==e['checkpoint'], 'Bad checkpoint')
    else:
        check(read(root/'remote_hashes.json')=={'pred.npz':e['files']['pred.npz'],'last.pth':e['checkpoint']}, 'Remote digest')
    check({'ci33_increment.py','ci33_increment_trial.py','ci33_witness.py'}<=m['source'].keys() and
          all(audit.sha(Path(__file__).parent/k)==h for k,h in m['source'].items()), 'Source drift')
    fit = population(data,'outer')
    check(m['groups']==grammar(fit)[:2], 'Prior leakage')
    np.testing.assert_array_equal(m['prior'], ((fit.sum(0)+1)/(len(fit)+2)).astype('float32'))
    logs = [json.loads(s) for s in (root/'events.jsonl').read_bytes().splitlines()]
    logs = [r for r in logs if r['event']!='stdout_lost']
    cov = [r for r in logs if r['event']=='coverage']
    check(len(cov)==4 and all(all(x[k]==r[k] for k in ('order','step','epoch','n','pairs')) for x,r in zip(cov,history))
          and logs[0]['identity']==e['identity'] and logs[-1]['event']=='complete' and logs[-1]['scores']==e['scores']
          and logs[-1]['digest']==e['files']['pred.npz'] and not any(r['event']=='failed' for r in logs), 'Order or receipt')
    updates = [r for r in logs if r['event']=='update']
    expected = set(range(100,1557,100)) | {389*i+1 for i in range(4)} | {389*i for i in range(1,5)}
    check({r['step'] for r in updates}==expected and all(len(r['objective'])==5 and np.isfinite(r['objective']).all()
          and (r['epoch']!=1 or len(set(r['objective']))==1) for r in updates), 'Update audit')
    grad = read(root/'gradients.json')
    check(set(grad)==set(ARMS) and grad['original']['max_error']<1.e-5, 'Missing probe')
    for k in ARMS[1:]:
        t = grad[k]
        check(set(t['projected'])=={'detail.alpha','detail.cond.0.weight','detail.cond.0.bias','detail.cond.2.weight'} and
              all(0<x<float('inf') for x in t['projected'].values()) and t['valid']==30 and 0<t['active']<=1 and
              0<t['weight']<=1 and t['applied']==(k!='anchor'), 'Gradient isolation: '+k)
    check(all(0<grad['increment']['relative_to_'+k]<float('inf') for k in ['task','literal','other_action']), 'CF gradient')
    return m,e,grad


def verify(data,run):
    root=data/run
    _,meta,y,g,n=cond.load(data,'outer'); tau=np.asarray(meta['tau'])
    m,e,grad=protocol(data,root,y,n,tau)
    with np.load(root/'pred.npz',allow_pickle=False) as d:
        rows,trace=decode(d,m,y,g,n,tau)
    check(set(e['scores'])==set(rows) and all(count(y,z>=dec.logit(tau))==e['scores'][k] for k,z in rows.items()),'Scores')
    report=score(rows['original_live'],rows,y,g,tau)
    versus={}
    for k in ('anchor_live','literal_live','other_action_live','increment_static','increment_same','increment_swap'):
        s=score(rows[k],{'main':rows['increment_live']},y,g,tau)['scores']['main']
        versus[k]={j:s[j] for j in ('corrected','harmed','equal_tp','delta_ci')}
        versus[k]['delta']=np.subtract(s['f1'],e['scores'][k]).tolist()
    verdict=gates(report['scores'],versus['anchor_live'])
    report.update(gates=verdict,advance_second_seed=all(verdict.values()),trace=trace,versus=versus,
                  literal_improved=versus['literal_live']['delta'][0]>0,gradient=grad['increment'],
                  reference_f1_match=e['scores']['original_live']==read(data/'ci29_ci33fine01/joint_replay.json')['f1'],
                  n=len(y),groups=len(set(g)),identity=m['identity'],independent_test=False,
                  receipt=audit.sha(root/'COMPLETE.json'),verifier=audit.sha(Path(__file__)))
    audit.save(root/'verified.json',report)
    for k,v in report['scores'].items():print(k,np.round(v['f1'],6),v['equal_tp'])
    print('GATES',verdict,'literal_delta',versus['literal_live']['delta'])


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True)
    ap.add_argument('--run',default='ci29_ci33increment01');verify(**vars(ap.parse_args()))
