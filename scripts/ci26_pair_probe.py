"""Measure semantic exclusions separately from direction and margin failures at fixed sites."""
import argparse
import hashlib
import random
from pathlib import Path

import numpy as np
import torch

from ci26_joint_check import guided, observe
from ci26_locus_trial import matched, two_reads
from ci26_pair_edges import association, funnel
from ci26_transport import snapshot
from fate_oia.engine.ci26_base import atomic, digest_state, file_sha256, loader, prefix, task_state, truth
from fate_oia.engine.ci26_deploy import views
from fate_oia.engine.ci26_learn import reader_splits
from fate_oia.models.ci26_policy import margin, start


@torch.no_grad()
def measure(net, dep, cpu):
    pol = net.foundation.trunk.acquisition
    s = views(net, dict(image=cpu['image'].cuda()), dep, True)
    st = start(s)
    ins = guided(pol, s, st, 0)
    if not ins['legal'].all() or ins['op'].any() or not (ins['permission'].sum(-1) == 2).all():
        raise ValueError('Unexpected live mask')
    if not ins['permission'].gather(2, ins['partner'][..., None]).all():
        raise AssertionError('Partner not allowed')
    active = observe(pol, s, st, 0, ins)
    salts = [int(hashlib.sha256(n.encode()).hexdigest()[:7], 16) for n in cpu['file_name']]
    cells, sites = matched(ins['centers'], ins['sites'], pol.reader.center,
                           torch.tensor(salts, device=st['p'].device))
    v = pol.reader.purchase(s, cells, ins['op'], ins['legal'], sites=sites)
    sham = observe(pol, s, st, 0, ins, v)
    # Counterfactual mask relaxation is diagnostic only, never used as a policy.
    def unmask(obs):
        relaxed = dict(ins, permission=torch.ones_like(ins['permission']))
        d, _ = pol.steps[0].proposal(obs['e'], relaxed)
        d = d.masked_fill(((st['p'] == 0) | (st['p'] == 1))[:, None], 0.)
        torch.testing.assert_close(d*ins['permission'], obs['proposal'], rtol=0, atol=0)
        return d
    m = margin(s, st)
    return dict(m=m, y=truth(cpu).bool(), live=unmask(active), sham=unmask(sham),
                perm=ins['permission'], partner=ins['partner'], sparse=two_reads(m))


def report(rows, links, fit):
    m, y = rows['m'], rows['y']
    ix = np.arange(len(m))[:, None]
    r = np.arange(4, 25)[None, :]
    a = np.array(fit['partner'])[None, :]
    sign = np.array(fit['sign'])[None, :]
    allowed = links[r, a]
    seen = rows['perm'][ix, r, a]
    reverse = rows['perm'][ix, a, r]
    if (seen & ~allowed).any() or (reverse & ~allowed).any():
        raise AssertionError('Illegal pair')
    def count(mask):
        return mask.sum(0).tolist()
    summary = dict(allowed=allowed[0].tolist(), support=count(y[:,4:]),
                   nominated=count(seen), reverse=count(reverse),
                   nominated_positive=count(seen & y[:,4:]),
                   reverse_positive=count(reverse & y[:,4:]),
                   any_positive=count((reverse | seen) & y[:,4:]),
                   actual_partners=np.stack([(rows['partner'][:,4:] == i).sum(0) for i in range(4)],1).tolist())
    def compare(act, q, mask):
        def pair(x):
            return np.stack((x[ix, act], x[ix, r]), -1)
        def edits(k):
            return np.stack((rows[k][ix, q, act], rows[k][ix, q, r]), -1)
        return funnel(pair(y), pair(m), edits('live'), edits('sham'), mask)
    # Forward direction = a reason question offering its evidence to one action.
    # The reciprocal count enumerates possible pairs, not independent requests.
    stats = {}
    for group, subset in [('all', r >= 4), ('turn', r >= 13), ('inhibit', sign < 0), ('support', sign > 0)]:
        scope = np.broadcast_to(subset, seen.shape)
        for label, mask in [('all',scope), ('positive',scope & y[:,4:]),
                            ('near',scope & rows['sparse'][:,4:])]:
            out = dict(selected=compare(a,r,mask & seen), blocked=compare(a,r,mask & ~seen),
                       restored=compare(a,r,mask), reverse=compare(a,a,mask),
                       actual=compare(rows['partner'][:,4:],r,mask))
            if group in ('turn', 'inhibit'):
                out['opposite'] = compare(np.where(a >= 2, 5-a, a),r,mask)
            stats[group+'_'+label] = out
    return dict(coverage=summary, flow=stats)


@torch.no_grad()
def run(root, dest, tag, train_n, hold, batch):
    if dest.exists() or root.resolve() in dest.resolve().parents or min(train_n, hold, batch) < 1:
        raise ValueError('Fresh diagnostic outside training folder required')
    meta, sha, cfg, ds, splits, net, dep = snapshot(root, tag)
    before = digest_state(task_state(net))
    roles = reader_splits(ds, splits, meta['config']['repair'])
    rng = random.Random(meta['seed']+481)
    a, b = rng.sample(roles['proposal'], train_n), rng.sample(roles['route'], hold)
    def names(ids):
        return [ds.samples[i].file_name for i in ids]
    def labels(ids):
        return np.array([ds.samples[i].action+ds.samples[i].reason for i in ids])
    if set(map(prefix,names(a))) & set(map(prefix,names(b))):
        raise ValueError('Sources overlap')
    fit = association(labels(a))
    full = association(labels(splits['B']))  # descriptive only, not used for interventions
    print('FIT', fit['partner'], fit['sign'], flush=True)
    links = net.foundation.trunk.acquisition.reader.links.cpu().numpy()
    if not np.array_equal(links, links.T):
        raise ValueError('Directed edge drift')
    rows, order = [], []
    for cpu in loader(ds, b, cfg, batch, 0, meta['seed']):
        rows.append({k:v.cpu().numpy() for k,v in measure(net,dep,cpu).items()})
        order.extend(cpu['file_name'])
        if len(order)%300 == 0 or len(order)==hold:
            print('PAIR', len(order), torch.cuda.max_memory_reserved()//2**20, flush=True)
    x = {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    if order != names(b) or not np.array_equal(x['y'], labels(b)) or not np.isfinite(x['live']).all():
        raise ValueError('Label or score drift')
    if before != digest_state(task_state(net)):
        raise RuntimeError('Primary changed')
    result = report(x,links,fit)
    print(result['coverage']['allowed'], result['flow']['turn_positive']['restored'],flush=True)
    paths = [Path(__file__), *(Path(__file__).with_name('ci26_'+n+'.py') for n in
                              ('joint_check','locus_trial','transport','pair_edges'))]
    atomic(dest,dict(identity=meta['identity'],base=sha,calibration=dep['hash'],tag=tag,train=names(a),hold=order,
        fit=fit,full=full,links=links[4:,:4].tolist(),inputs={v.name:file_sha256(v) for v in paths},report=result,
        scope='Train only; primary saw all. Calibrated first guided question, exact sites fixed. No approval. '
              'Counts are possible question/target pairs, not independent outcomes or policy performance. '
              'Relaxed mask uses untrained edges. Statistical association is not causality.'))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('tag')
    for k,n in (('train_n',3000),('hold',1500),('batch',6)):
        p.add_argument('--'+k,type=int,default=n)
    run(**vars(p.parse_args()))
