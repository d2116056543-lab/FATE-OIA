"""Independent verification of the fixed-threshold directional ranking trial."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from ci33_align_verify import PARENT, OWNER, read, digest, check, archive, axis, dec, audit, cond, count, score, slices
from ci33_parity_verify import compare, paired_p
from ci33_moments import grammar, population

ARMS = ['original', 'd0', 'protected', 'sham', 'coupled']


def protocol(data, root, y, n, tau):
    m, e = [read(root/f) for f in ('manifest.json', 'COMPLETE.json')]
    old, _, extra, history = archive(data/'ci29_ci33fine01', y, n, tau)
    check(m['identity'] == e['identity'] == digest({k:v for k,v in m.items() if k != 'identity'}) and e['exact']
          and (m['fit'], m['outer'], e['steps'], e['n']) == (11646, 3124, 1556, 3124) and not m['uses_test']
          and not m['feature_cache'] and m['task_init'] == 'fresh' and m['arms'] == ARMS and
          all(m[k] == old[k] for k in ('seed','split','tau')) and m['public'] == old['frozen'], 'Protocol drift')
    plan = dict(parent=old['plan'], arms=ARMS, first_active_epoch=2, reason_scale=1., add_only=[2,3],
                derivative='bounded positive increment, per endpoint', sham='cyclic within action, truth and view',
                train_only=True)
    check(m['plan'] == plan and m['groups'] == grammar(population(data,'outer'))[:2] and
          np.array_equal(m['prior'], extra['prior']), 'Settings drift')
    check(all(set(a) == set(ARMS) for a in (m['initial'],e['trained'],e['scores'],m['parameters'])) and
          len(set(m['initial'].values())) == 1 and len(set(e['trained'].values())) == 5 and
          e['trained']['original'] == PARENT and set(m['parameters'].values()) == {1108777}, 'Capacity or replay')
    check({'ci33_dpr.py','ci33_dpr_trial.py','ci33_mjs_trial.py','ci33_witness.py'} <= set(m['source']) and
          all(Path(k).name == k and audit.sha(Path(__file__).parent/k) == v for k,v in m['source'].items()), 'Code')
    check(set(e['files']) == {'pred.npz','gradients.json','alignment.json'} and not list(root.glob('*.part')) and
          all(audit.sha(root/k) == v for k,v in e['files'].items()) and audit.sha(root/'last.pth') == e['checkpoint'],
          'Checkpoint or files')
    log = [json.loads(s) for s in (root/'events.jsonl').read_bytes().splitlines() if b'stdout_lost' not in s]
    cov = [v for v in log if v['event'] == 'coverage']
    updates = [v for v in log if v['event'] == 'update']
    check(log[0]['identity'] == e['identity'] and log[-1]['event'] == 'complete' and log[-1]['scores'] == e['scores']
          and log[-1]['digest'] == e['files']['pred.npz'] and [r['n'] for r in log if r['event'] == 'eval'] ==
          [30,900,1800,2700,3124] and [r['n'] for r in log if r['event'] == 'placebo'] == [1312] and
          len(cov) == 4 and not cov[0]['totals'] and all(all(a[k] == b[k] for k in ('epoch','n','step','order'))
          for a,b in zip(cov,history)), 'Incomplete training or evaluation')
    expected = {*range(100,1557,100), *[389*i+1 for i in range(4)], *[389*i for i in range(1,5)]}
    check([u['step'] for u in updates] == sorted(expected), 'Update sequence')
    for u in updates:
        t = u['step']; r = t/1556.
        lr = .00075*min(1.,r/.08)*(.55+.45*math.cos(math.pi*max(0.,r-.08)/.92))
        check(len(u['objective']) == 5 and np.isfinite(u['objective']).all() and abs(lr-u['lr']) < 1.e-12 and
              u['epoch'] == (t-1)//389+1 and u['n'] == min(11646,30*((t-1)%389+1)) and
              (t>389 or len(set(u['objective'])) == 1), 'Warmup/optimizer mismatch')
    for a,b in zip(cov[1:],history[1:]):
        check(all(a['totals'][k] == b['pairs'] for k in ARMS), 'Changed pair eligibility')
    probes = {str(r['step']):r['stats'] for r in log if r['event'] == 'probe'}
    check(list(probes) == ['1','390','584','1200'] and probes['390'] == read(root/'gradients.json') and
          probes['584'] == read(root/'alignment.json') and all(set(v) == set(ARMS) for v in probes.values()), 'Probes')
    check(all(d == dict(active=False, base=updates[0]['objective'][0], extra=0.) for d in probes['1'].values()), 'Warmup')
    for t in ('390','584','1200'):
        q = probes[t]
        check(q['original']['max_error'] < 1.e-5, 'Deployment mismatch')
        for k in ARMS[1:]:
            v = q[k]
            check(np.isfinite([v['ratio'],v['action'],v['reason'],v['witness'],v['cosine']]).all() and
                  abs(v['cosine']) <= 1.000001 and (k == 'coupled' or v['reason'] == 0.), 'Unexpected path')
            if k in ('protected','coupled'):
                check(v['blank'] == v['moved'] == 0. and v['mass'][:2] == [0.,0.], 'Unlabelled credit')
    q = probes['390']
    check(len({q[k]['base'] for k in ARMS[1:]}) == 1 and q['protected']['mass'] == q['sham']['mass'] ==
          q['coupled']['mass'] and q['sham']['moved'] > 0., 'First intervention not matched')
    check(all(any(probes[t][k]['action'] > 0 and probes[t][k]['witness'] > 0 for t in ('390','584','1200'))
              for k in ARMS[1:]) and q['coupled']['reason'] > 0., 'Disconnected arm')
    return m, e, extra, probes


def error_ledger(y, prior, current, cut):
    truth = y[:,2:4]; a = prior[:,2:4] >= cut[2:4]; b = current[:,2:4] >= cut[2:4]
    s = y[:,13:19].reshape(-1,2,3).any(2); r = y[:,19:25].reshape(-1,2,3).any(2)
    out = {}
    for name, mask in dict(silent=~s&~r, support=s&~r, restriction=r&~s, both=s&r).items():
        out[name] = {}
        for label, val in (('fp',False),('fn',True)):
            pop = mask & (truth == val)
            was = pop & (a != truth); now = pop & (b != truth)
            out[name][label] = dict(n=int(pop.sum()), before=int(was.sum()), after=int(now.sum()),
                                    fix=int((was & ~now).sum()), harm=int((now & ~was).sum()))
    check(sum(t['n'] for v in out.values() for t in v.values()) == len(y)*2, 'Overlapping groups')
    check(out['restriction']['fp']['before'] == 476 and sum(v['before'] for v in out['silent'].values()) == 620,
          'Baseline slice mismatch')
    known = y[:,13:19].reshape(-1,2,3)
    hits = (known & (current[:,13:19] >= cut[13:19]).reshape(-1,2,3)).any(2)
    out['marked_support_baseline_fn'] = dict(total=int((truth&~a&s).sum()), found=int((truth&~a&s&hits).sum()),
                                            both_correct=int((truth&~a&s&hits&b).sum()))
    return out


def verify(data, root):
    _, meta, y, g, names = cond.load(data, 'outer')
    tau = np.asarray(meta['tau']); cut = dec.logit(tau)
    m, e, extra, probes = protocol(data, root, y, names, tau)
    _, _, cy, cg, cn = cond.load(data, 'cal')
    check(len(set(g)) == 1941 and not set(cg)&set(g), 'Prefixes')
    live, controls, trace, view_only = {}, {}, {}, {}
    with np.load(root/'pred.npz', allow_pickle=False) as d:
        for k, val in [('names',names),('y',y),('tau',tau)]:
            np.testing.assert_array_equal(d[k], val)
        for i, k in enumerate(['paired_native','paired_flip']):
            np.testing.assert_array_equal(d['original_views'][:,i], extra[k])
        calnames = d['cal_names']
        check(len(calnames) == len(set(calnames)) == 1312 and set(calnames) == set(cn) and
              d['cal_views'].shape == (1312,2,25) and np.isfinite(d['cal_views']).all(), 'Calibration rows')
        np.testing.assert_array_equal(d['cal_y'][calnames.argsort()], cy[cn.argsort()])
        for k in ARMS:
            v = d[k+'_views']; w = d[k+'_edges']; field = d[k+'_field']
            check(v.shape == field.shape == (3124,2,25) and np.isfinite(v).all() and np.isfinite(field).all()
                  and w.shape == (4,21) and np.count_nonzero(w) == 21 and np.isfinite(w).all() and
                  np.array_equal(abs(w).argmax(0),OWNER) and (w.sum(0)[:15]>0).all() and (w.sum(0)[15:]<0).all(),
                  'Wrong roles or tensor shapes')
            spec = dict(prior=m['prior'],groups=m['groups'],mirror=.25,tau=m['tau'],reflect=dec.PI.tolist(),edges=w.tolist())
            def decode(q):
                return axis.read(q[:,0],q[:,1],spec)
            z = live[k] = decode(v)
            check(count(y,z>=cut) == e['scores'][k], 'Independent F1')
            raw = dec.signed_readout(v[:,0],v[:,1],w,m['prior'],mode='mirror_only')
            view_only[k] = raw
            changes = d[k+'_changed']
            check(changes.shape == (3124,2,4) and changes.dtype == np.uint8 and changes.max() <= 96, 'Addresses')
            trace[k] = (.75*changes[:,0]+.25*changes[:,1,[0,1,3,2]]).mean(0).tolist()
            controls[k] = dict(field=compare(z,decode(field),y,tau), unprojected=compare(z,raw,y,tau))
            for mode in ('static','misroute','no_cond','no_visual'):
                a = d[k+'_'+mode]
                check(a.shape == (3124,2,4) and np.isfinite(a).all(), 'Intervention')
                alt = v.copy(); alt[:,:,:4] = a
                controls[k][mode] = compare(z,decode(alt),y,tau)
    base = live['original']
    check(count(y,base>=cut) == read(data/'ci29_ci33fine01/joint_replay.json')['f1'], 'Parent readout')
    result = score(base, live, y, g, tau, 4000)
    by_group = {k:error_ledger(y,base,z,cut) for k,z in live.items()}
    match, gates = {}, {}
    for k in ARMS[1:]:
        z = live[k]; s = result['scores'][k]; d = s['decomposition']; row = match[k] = {}
        for c in ('original','d0','sham','protected'):
            if c == k:
                continue
            row[c] = compare(z, live[c], y, tau)
            row[c]['action_p'] = paired_p(y, z>=cut, live[c]>=cut, g)
        row['raw'] = compare(view_only[k],view_only['original'],y,tau)
        if k == 'sham':
            continue
        groups = by_group[k]
        gates[k] = dict(action=s['f1'][0] >= .757 and s['equal_tp'][0] >= 10 and s['delta_ci'][0][0] > 0,
                        ranking=all(d['classes'][j]['rank'] > 0 for j in (2,3)),
                        reason=s['f1'][2] >= .5065 and s['equal_tp'][1] >= 0 and d['rank'][1] > 0,
                        preserved=sum(a['after'] for a in groups['silent'].values()) <= 620,
                        matched=row['sham']['equal_tp'][0] >= 5 and row['sham']['delta'][0] > 0 and
                                row['sham']['action_p'] < .05)
    result.update(identity=m['identity'], receipt=audit.sha(root/'COMPLETE.json'), verifier=audit.sha(Path(__file__)),
                  n=len(y), groups=len(set(g)), independent_test=False, controls=controls, positions_replaced=trace,
                  gradients=probes, ledger=by_group, contrasts=match, gates=gates,
                  admit=[k for k,v in gates.items() if all(v.values())],
                  slices={k:slices(base,z,y,tau) for k,z in live.items()},
                  scope='Repeated-use training-side screen; only protected vs sham isolates directional selection. '
                        'Coupled vs protected isolates reason credit. One seed, no independent test.')
    return result


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--name', default='ci29_ci33dpr01')
    args = ap.parse_args(); root = args.data/args.name
    res = verify(args.data, root)
    audit.save(root/'verified.json', res)
    print('VERIFIED', res['identity'], res['admit'])
    for arm, row in res['scores'].items():
        print(arm, row['f1'][::2], row['corrected'], row['harmed'], row['equal_tp'], row['delta_ci'])
