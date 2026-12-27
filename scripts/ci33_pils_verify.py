"""Verify independent training arms, then replay mode-specific and deployed predictions."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

from ci33_jec_verify import (PARENT, OWNER, read, digest, check, archive, axis, dec, audit, cond,
                             count, score, grammar, population, error_ledger, compare, paired_p,
                             fixed_volume, test_delta, marginal, explain)


ID = '3457f813e4d0afcba07fdcc4cd246bdacbdd4ce7b913e13c82827b1d5b3cd45e'
ARMS = ['original', 'capacity', 'sham', 'source', 'pils']


def protocol(data, root, y, n, tau):
    m,e = [read(root/k) for k in ('manifest.json','COMPLETE.json')]
    base,_,extra,history = archive(data/'ci29_ci33fine01', y,n,tau)
    check(m['identity']==e['identity']==ID==digest({k:v for k,v in m.items() if k!='identity'}) and e['exact'] and
          m['arms']==ARMS and [m['fit'],m['outer'],e['steps'],e['n']]==[11646,3124,1556,3124] and
          not m['uses_test'] and not m['feature_cache'] and m['task_init']=='fresh' and
          m['public']==base['frozen'] and all(m[k]==base[k] for k in ['seed','split','tau']), 'Protocol')
    check(m['plan']['parent']==base['plan'] and m['groups']==grammar(population(data,'outer'))[:2] and
          np.array_equal(m['prior'],extra['prior']), 'Settings')
    check(set(m['initial'])==set(e['trained'])==set(e['scores'])==set(ARMS) and len(set(m['initial'].values()))==1 and
          len({m['extended'][k] for k in ARMS[1:]})==1 and e['trained']['original']==PARENT and
          m['parameters']=={k:1108777+(0 if k=='original' else 12735) for k in ARMS} and
          len(set(e['trained'].values()))==len(ARMS), 'Initialization or trained identity')
    check({'ci33_pils.py','ci33_pils_trial.py','ci33_mjs_trial.py','ci33_witness.py'}<=set(m['source']) and
          all(Path(k).name==k and audit.sha(Path(__file__).parent/k)==v for k,v in m['source'].items()), 'Source')
    check(set(e['files'])=={'pred.npz','gradients.json','alignment.json'} and not list(root.glob('*.part')) and
          all(audit.sha(root/k)==v for k,v in e['files'].items()) and audit.sha(root/'last.pth')==e['checkpoint'], 'Files')
    log = [json.loads(s) for s in (root/'events.jsonl').read_bytes().splitlines() if b'stdout_lost' not in s]
    cov = [v for v in log if v['event']=='coverage']
    updates = [v for v in log if v['event']=='update']
    check(log[0]['identity']==m['identity'] and log[-1]['event']=='complete' and log[-1]['scores']==e['scores'] and
          log[-1]['digest']==e['files']['pred.npz'] and [r['n'] for r in log if r['event']=='eval']==[30,900,1800,2700,3124]
          and len(cov)==len(history)==4 and not cov[0]['totals'] and
          all(all(a[k]==b[k] for k in ('epoch','n','step','order')) for a,b in zip(cov,history)), 'Coverage')
    for a,b in zip(cov[1:],history[1:]):
        check(all(a['totals'][k]==b['pairs'] for k in ARMS), 'Pair ledger')
    seq = {*range(100,1557,100),*[389*i+1 for i in range(4)],*[389*i for i in range(1,5)]}
    check([u['step'] for u in updates]==sorted(seq), 'Missing update')
    for u in updates:
        t = u['step']
        r = t/1556.
        lr = .00075*min(1.,r/.08)*(.55+.45*math.cos(math.pi*max(0.,r-.08)/.92))
        check(len(u['objective'])==5 and np.isfinite(u['objective']).all() and abs(lr-u['lr'])<1.e-12 and
              u['epoch']==(t-1)//389+1 and u['n']==min(11646,30*((t-1)%389+1)) and
              (t>389 or len(set(u['objective']))==1),'Optimizer or warmup')
    probes = {str(d['step']):d['stats'] for d in log if d['event']=='probe'}
    check(list(probes)==['1','390','584','1200'] and probes['390']==read(root/'gradients.json') and
          probes['584']==read(root/'alignment.json') and all(set(v)==set(ARMS) for v in probes.values()), 'Probes')
    for step in ('390','584','1200'):
        d = probes[step]
        check(d['pils']['coverage']==d['source']['coverage'] and d['capacity']['split']==0 and
              d['original']['max_error']<1.e-5 and all(d[k]['split']>0 and d[k]['kv']>0 and
              np.isfinite(list(d[k].values())).all() for k in ARMS[2:]), 'Gradient path')
    return m,e,extra,probes


def routes(prob, value, overlap, union):
    check(prob.ndim==4 and prob.shape==value.shape==overlap.shape and prob.shape[1:]==(2,4,3) and
          union.shape==prob.shape[:-1] and np.isfinite(value).all() and (prob>=0).all() and
          (overlap>=0).all() and (overlap<=1).all() and (union>=96).all() and (union<=288).all(), 'Router geometry')
    np.testing.assert_allclose(prob.sum(-1), 1., atol=2.e-6, rtol=0.)
    intersections = 192*overlap/(1+overlap)
    np.testing.assert_allclose(intersections, np.rint(intersections), atol=1.e-5, rtol=0.)
    triple = union.astype(float)-288+np.rint(intersections).sum(-1)
    check((triple>=0).all() and (triple<=np.rint(intersections).min(-1)).all(), 'Infeasible triple intersection')
    def entropy(p):
        return -(p*np.log(np.maximum(p,1.e-50))).sum(-1)
    marginal_h = entropy(prob.mean(0)).mean(0)
    conditional_h = entropy(prob).mean((0,1))
    return dict(jaccard=overlap.mean((0,1,3)).tolist(), distinct=union.mean((0,1)).tolist(),
                entropy=conditional_h.tolist(), marginal_entropy=marginal_h.tolist(),
                information=(marginal_h-conditional_h).tolist(),
                top_probability=prob.max(-1).mean((0,1)).tolist(),
                evidence_std=value.std(-1).mean((0,1)).tolist(),
                weighted_vs_mean=np.abs(((prob-1/3)*value).sum(-1)).mean((0,1)).tolist())


def native(base,value,prob,states):
    """Replay the saved readout including CUDA's batch-dependent TF32 matrix multiply."""
    import torch
    torch.set_float32_matmul_precision('high')
    def join(x):
        return torch.as_tensor(np.concatenate((x[:,0],x[:,1])),dtype=torch.float32,device='cuda')
    def split(x):
        return torch.stack(x.chunk(2),1).cpu().numpy()
    matrix=torch.as_tensor(states,dtype=torch.float32,device='cuda')
    energy, outputs, limits=[],[],[]
    for pos in range(0,len(base),30):
        prior,v,w=[join(q[pos:pos+30]) for q in (base,value,prob)]
        anchor=v[:,:,0]
        mix=anchor+((v-anchor.unsqueeze(-1))*w).sum(-1)
        e=prior+mix@matrix.T
        t=e.unsqueeze(-1)
        logits=torch.logsumexp(t.masked_fill(matrix==0,-torch.inf),1)-torch.logsumexp(t.masked_fill(matrix==1,-torch.inf),1)
        energy.append(split(e))
        outputs.append(split(logits))
        # Quantize the endpoints with the same matmul geometry before forming the odds envelope.
        endpoints=[]
        for op in (torch.amin,torch.amax):
            unary=(op(v,-1)@matrix.T)[:,[1,2,4,8]]
            endpoints.append(split(unary))
        limits.append(np.stack(endpoints,-1))
    return tuple(np.concatenate(t) for t in (energy,outputs,limits))


def reconstruct(d, k, states, views):
    def get(key):
        return d[k+'_'+key].astype(float)
    en = get('energy')
    check(en.shape==(3124,2,16) and views.shape==(3124,2,25) and np.isfinite(views).all(), 'View shape')
    np.testing.assert_allclose(marginal(en,states), views[:,:,:4], atol=1.e-5, rtol=1.e-6)
    if k=='original':
        return {}
    prob,value = get('prob'),get('evidence')
    detail = routes(prob,value,get('jaccard'),get('union'))
    base = get('prior_energy')
    for mode, w in [('live',prob),('uniform',np.full_like(prob,1/3)),('rotate',np.roll(prob,1,-1))]:
        estimate = base + (w*value).sum(-1) @ states.T
        actual,logits,limits=native(base,value,w,states)
        np.testing.assert_allclose(marginal(actual.astype(float),states),logits,atol=1.e-5,rtol=1.e-6)
        if mode=='live':
            np.testing.assert_array_equal(actual,en)
            np.testing.assert_array_equal(logits,views[:,:,:4])
            detail['energy_replay_error'] = float(np.abs(actual-en).max())
            detail['ideal_vs_native'] = float(np.abs(estimate-en).max())
        elif k=='pils':
            np.testing.assert_array_equal(logits,get(mode))
        if mode=='uniform': uniform=logits.astype(float)
    return detail,limits.astype(float),uniform


def route_box(prior, value, states):
    # With one action weight varying, the odds are (a+b*t)/(c+d*t), t=exp(weight).
    # The derivative has constant sign. Repeating per coordinate gives 16 corners.
    lo, hi = value.min(-1), value.max(-1)
    limits = np.stack([marginal(prior + np.where(bits,hi,lo) @ states.T, states) for bits in states])
    return limits.min(0), limits.max(0)


def opportunity(d, k, states, views, z, cut, y, limits, uniform_views):
    prior = d[k+'_prior_energy'].astype(float)
    low, high = route_box(prior,limits,states)
    offset = z[:,:4] - dec.combine(views[:,0].astype(float),views[:,1].astype(float))
    def deployed(x):
        return dec.combine(x[:,0],x[:,1]) + offset
    a, b = deployed(low), deployed(high)
    u = deployed(uniform_views)
    m = z[:,:4]
    eps = 2.e-5
    check(((a-eps<=m)&(m<=b+eps)&(a-eps<=u)&(u<=b+eps)).all(),'Invalid route bound')
    ok, uniform, truth = m>=cut[:4], u>=cut[:4], y[:,:4]
    possible = (a-eps<cut[:4]) & (b+eps>=cut[:4])
    good = ok==truth
    best = np.where(possible,truth,ok)
    def macro(bits):
        return float((2*(bits&truth).sum(0)/(bits.sum(0)+truth.sum(0))).mean())
    return dict(span=(b-a).mean(0).tolist(), switchable=possible.sum(0).tolist(),
                errors=(~good).sum(0).tolist(), reachable_errors=(possible&~good).sum(0).tolist(),
                near_bound=((abs(a-cut[:4])<=eps)|(abs(b-cut[:4])<=eps)).sum(0).tolist(),
                vs_uniform_fix=(good&(ok!=uniform)).sum(0).tolist(),
                vs_uniform_harm=(~good&(ok!=uniform)).sum(0).tolist(),
                mean_abs_shift=np.abs(m-u).mean(0).tolist(),
                live_macro=macro(ok),uniform_macro=macro(uniform),relaxed_oracle_macro=macro(best),
                scope='Per-bit hindsight bound; arbitrary convex weights per view, fixed evidence and reason message. '
                      'Not a simultaneous prediction or a selection criterion. Numerical envelope padded by 2e-5.')


def common(base, static, coarse, z, cut, y):
    b = base[:,:4]>=cut[:4]
    hit = b==y[:,:4]
    new = z[:,:4]>=cut[:4]
    agree = (b==(static[:,:4]>=cut[:4])) & (b==(coarse[:,:4]>=cut[:4]))
    fix = int((agree & ~hit & (new!=b)).sum())
    harm = int((agree & hit & (new!=b)).sum())
    check(int((agree & ~hit).sum())==1957, 'Three-path reference error count')
    return dict(errors=1957, correct=int((agree & hit).sum()), fix=fix, harm=harm, net=fix-harm)


def verify(data, root):
    _,meta,y,g,n = cond.load(data,'outer')
    tau = np.asarray(meta['tau'])
    cut = dec.logit(tau)
    m,end,extra,probes = protocol(data,root,y,n,tau)
    check(len(set(g))==1941 and not set(cond.load(data,'cal')[3]) & set(g), 'Prefix overlap')
    states = ((np.arange(16)[:,None]>>np.arange(4))&1)
    live, dynamics, details, controls = {}, {}, {}, {}
    with np.load(root/'pred.npz',allow_pickle=False) as d:
        for key,ref in [('names',n),('y',y),('tau',tau),('states',states)]:
            np.testing.assert_array_equal(d[key],ref)
        for i,key in enumerate(['paired_native','paired_flip']):
            np.testing.assert_array_equal(d['original_views'][:,i],extra[key])
        for k in ARMS:
            v,w = d[k+'_views'],d[k+'_edges']
            check(w.shape==(4,21) and np.count_nonzero(w)==21 and np.array_equal(abs(w).argmax(0),OWNER) and
                  (w.sum(0)[:15]>0).all() and (w.sum(0)[15:]<0).all(), 'Polarity')
            spec = dict(prior=m['prior'],groups=m['groups'],mirror=.25,tau=m['tau'],reflect=dec.PI.tolist(),edges=w.tolist())
            def decode(q):
                return axis.read(q[:,0],q[:,1],spec)
            z = live[k] = decode(v)
            check(count(y,z>=cut)==end['scores'][k], 'Replay '+k)
            rebuilt = reconstruct(d,k,states,v)
            if k=='original':
                dynamics[k]=rebuilt
            else:
                dynamics[k],limits,uniform=rebuilt
                dynamics[k]['opportunity'] = opportunity(d,k,states,v,z,cut,y,limits,uniform)
            details[k] = explain(v,y,z,cut)
            if k in ('original','pils'):
                for mode in (['static','field'] if k=='original' else ['pils_static','pils_rotate','pils_uniform']):
                    q = v.copy()
                    q[:,:,:4] = d[mode]
                    controls[mode] = decode(q)
    base = live['original']
    b = base>=cut
    check(count(y,b)==read(data/'ci29_ci33fine01/joint_replay.json')['f1'], 'Anchor drift')
    report = score(base,live,y,g,tau,4000)
    quiet = ~y[:,13:].reshape(-1,2,2,3).any((1,3))
    ledger, contrasts = {}, {}
    for k,z in live.items():
        change = (fixed_volume(z,b)&y).astype(int)-(b&y).astype(int)
        row = report['scores'][k]
        check([int(change[:,:4].sum()),int(change[:,4:].sum())]==row['equal_tp'], 'Quota')
        ledger[k] = dict(silent_tp=int(change[:,2:4][quiet].sum()), marked_tp=int(change[:,2:4][~quiet].sum()),
                         by_label=change.sum(0).tolist(), side=error_ledger(y,base,z,cut),
                         rate=float((z[:,:4]>=cut[:4]).mean()-b[:,:4].mean()),
                         common=common(base,controls['static'],controls['field'],z,cut,y))
        if k!='pils':
            contrasts[k] = dict(test_delta(y,live['pils'],b,z,g), fixed_p=paired_p(y,live['pils']>=cut,z>=cut,g))
    ctl = {k:compare(live['pils' if k.startswith('pils_') else 'original'],z,y,tau) for k,z in controls.items()}
    t = report['scores']['pils']
    l = ledger['pils']
    gates = dict(action=t['f1'][0]>report['baseline']['f1'][0] and t['equal_tp'][0]>=10 and
                 min(l['by_label'][:4])>=-3 and contrasts['original']['p']<.05,
                 reason=t['f1'][2]>=.5055 and t['equal_tp'][1]>=1 and
                 all(details['pils'][k]>=details['original'][k] for k in ('support','restriction')),
                 matched=all(contrasts[k]['tp']>=5 and contrasts[k]['p']<.05 for k in ARMS[1:-1]),
                 rate=abs(l['rate'])<=.0015 and abs(t['decomposition']['rate'][0])<=.0015,
                 strata=min(l['silent_tp'],l['marked_tp'])>=0, common=l['common']['net']>=15)
    report.update(n=len(y), groups=len(set(g)), identity=ID, receipt=audit.sha(root/'COMPLETE.json'),
                  verifier=audit.sha(Path(__file__)), independent_test=False, probes=probes, donors=m['donors'],
                  controls=ctl, dynamics=dynamics, conditional=details, ledger=ledger, contrasts=contrasts,
                  gates=gates, admit=['pils'] if all(gates.values()) else [],
                  scope='Training side, one seed, no test. Common fixes on incorrect three-way agreements and harms '
                        'on correct three-way agreements. No names assigned to latent modes. Interpret entropy within '
                        'each view; all three queries execute, not a sparse-compute claim.')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--name',default='ci29_ci33pils01')
    args=parser.parse_args()
    root=args.data/args.name
    result=verify(args.data,root)
    audit.save(root/'verified.json',result)
    print(result['identity'],result['admit'])
