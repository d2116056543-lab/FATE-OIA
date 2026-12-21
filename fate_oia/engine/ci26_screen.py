"""Frozen first-read factorial controls. Never import audited labels into a policy."""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import torch

from fate_oia.engine.ci26_base import atomic, file_sha256, loader, replay, truth
from fate_oia.engine.ci26_bench import setup
from fate_oia.engine.ci26_deploy import views, metrics, NAMES
from fate_oia.engine.ci26_infer import restore
from fate_oia.engine.ci26_probe import counts
from fate_oia.models.ci26_policy import choose, margin, rank, start, take


def grant_tasks(gain):
    by_task = gain.unflatten(-1, (2, 2))
    guard = (by_task >= 0).all(-1) & (by_task[..., 0] > 0)
    priced = torch.where(guard[..., None], by_task, 0.).flatten(-2)
    allowed = torch.cat((guard[..., :1].expand(*guard.shape[:-1], 4),
                         guard[..., 1:].expand(*guard.shape[:-1], 21)), -1)
    return priced, allowed


def opportunity(dist, permit, scale):
    # A train-only estimate of the proposal scale, not an estimate of correctness.
    return (permit * torch.exp(-dist[:, None].abs()/scale.clamp_min(1.e-5))).sum(-1)


def train_scale(folder):
    # The v8 proposer was locked before the first route epoch. No test data used.
    num, den = np.zeros(25), np.zeros(25)
    names = []
    for path in sorted((folder/'exposure/read1_route').glob('01_*.npz')):
        with np.load(path,allow_pickle=False) as a:
            mask = a['permission'] & a['legal'][...,None]
            num += (abs(a['proposal'])*mask).sum((0,1))
            den += mask.sum((0,1))
            names.extend(a['names'])
    if len(set(names))!=945 or len(names)!=945 or not den.min():
        raise ValueError('Missing training exposure')
    return num/den


@torch.inference_mode()
def controls(deployed, images, scale):
    model, policy, dep = deployed
    s = views(model, {'image':images}, dep, True)
    ref, tau = dep['ref'], dep['tau']
    state = start(s)
    live,path = policy(s,ref)
    first = path[0]
    on = first['obs']['active'][:,0]
    menu = policy.menu(s,state,0)
    price = policy.price(s,state,0,menu,ref)
    out = {'orig':s['p0'], 'live':live['p'], 'used':live['spent']}
    def compare(key, ins, active, mode, allowed=None):
        obs = policy.observe(s,state,0,ins,active[:,None],mode)
        if allowed is not None:
            ins = dict(ins, permission=ins['permission'] & allowed)
        d = policy.approve(s,state,0,ins,obs,ref)
        if allowed is not None and (d['approved'] & ~allowed).any():
            raise AssertionError('Task veto bypassed')
        p = d['p'][:,0]
        changed = (p >= tau) != (s['p0'] >= tau)
        if (changed & ~ins['permission'][:,0]).any() or not torch.equal(p[~active],s['p0'][~active]):
            raise AssertionError('Unauthorized movement')
        out['p_'+key] = p
        out['use_'+key] = active
        out['eligible_'+key] = (ins['permission'][:,0] & active[:,None] & (margin(s,state).abs()<=1.50001))
    reach = opportunity(margin(s,state),price['direct'],scale).masked_fill(~menu['legal'],-1)
    test = choose(menu,reach.argmax(1))
    g, allowed = grant_tasks(price['one_gain'])
    i,act = rank(g,menu['legal'],policy.opt['cost_per_read'],ref['priority'])
    for mode in ('live','no_anchor'):
        compare('original_'+mode,first['ins'],on,mode)
        compare('reachable_matched_'+mode,test,on,mode)
        compare('reachable_free_'+mode,test,reach.max(1).values>policy.opt['cost_per_read'],mode)
        compare('separate_'+mode,choose(menu,i),act,mode,take(allowed,i[:,None]))
    if not torch.equal(out['p_original_live'],first['after']['p']):
        raise AssertionError('First-read reference changed')
    return {k:v.cpu().numpy() for k,v in out.items()}


def run(old, dest):
    if dest.exists() or old.resolve() in dest.resolve().parents:
        raise ValueError('Require new report outside reference')
    cfg, _, test, _, _ = setup(replay.load_config('configs/vetra_ci26.yaml'))
    deployed = restore(old/'deployment.pth')
    scale = torch.tensor(train_scale(old),device='cuda',dtype=torch.float)
    rows,names = [],[]
    for i,cpu in enumerate(loader(test,list(range(len(test))),cfg,15,6,20260806)):
        out = controls(deployed,cpu['image'].cuda(),scale)
        out['y'] = truth(cpu).bool().numpy()
        names += cpu['file_name']
        rows.append(out)
        if (i+1)%50==0:
            print('FROZEN_CONTROL',len(names),flush=True)
    z = {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    tau = deployed[2]['tau'].cpu().numpy()
    with np.load(old/'test/audit_best.npz',allow_pickle=False) as a:
        for k,v in (('names',names),('p',z['live']),('orig',z['orig']),('spent',z['used']),
                    ('tau',tau),('y',z['y']),('arm_one',z['p_original_live'])):
            if not np.array_equal(a[k],v):
                raise ValueError('Reference mismatch '+k)
    b = z['orig'] >= tau
    y = z['y']
    report = dict(rows=len(y), source=file_sha256(old/'deployment.pth'), train_scale=scale.tolist(),
                  exact_replay=True, test_selected_source=True, arms={})
    for key in z:
        if not key.startswith('p_'):
            continue
        tag = key[2:]
        pred = z[key]>=tau
        score = metrics(y,pred)
        info = dict(n=int(z['use_'+tag].sum()), reached_errors=counts(z['eligible_'+tag] & (b!=y)),
                    corrected=counts((b!=pred)&(pred==y)),harmed=counts((b!=pred)&(pred!=y)),
                    **{k:score[k] for k in NAMES})
        report['arms'][tag]=info
        print(tag,info,flush=True)
    atomic(dest,report)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    run(args.source,args.output)
