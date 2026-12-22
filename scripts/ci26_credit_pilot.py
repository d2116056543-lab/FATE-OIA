"""First-read credit assignment pilot, not a replacement for full training."""
import argparse
import base64
import copy
import json
from pathlib import Path
import random
import zlib

import numpy as np
import torch

from fate_oia.engine.ci26_base import (atomic, digest_state, file_sha256, loader, object_sha256,
                                       prefix, seed_all, truth)
from fate_oia.engine.ci26_bench import setup
from fate_oia.engine.ci26_deploy import metrics, views
from fate_oia.engine.ci26_infer import restore
from fate_oia.engine.ci26_learn import approve_loss, immediate_loss
from fate_oia.engine.ci26_online_loss import detached, repair_loss
from fate_oia.models.ci26_policy import start, margin
from fate_oia.engine.train_ci26 import source_id


ARMS = {'repeat': (False, 0.), 'isolate': (True, 0.), 'factor': (False, .25), 'joint': (True, .25)}


def make_arm(base, isolated, credit):
    pol = copy.deepcopy(base)
    pol.repair.update(isolate_risk=isolated, factor_credit=credit)
    block = pol.steps[0]
    block.proposal.requires_grad_(True)
    block.proposal.nominate.requires_grad_(False)
    block.proposal.shadow.requires_grad_(False)
    block.approval.requires_grad_(True)
    block.approval.shadow.requires_grad_(False)
    block.route.requires_grad_(True)
    block.route.navigation.requires_grad_(False)
    params = [p for p in pol.parameters() if p.requires_grad]
    return pol, torch.optim.AdamW(params, lr=.0004, weight_decay=.01), params


def train_one(pol, optim, params, s, y, ref, rng, update):
    torch.cuda.set_rng_state(rng)
    st = start(s)
    menu = pol.menu(s, st, 0)
    obs = pol.observe(s, st, 0, menu, menu['legal'])
    writer, diag = repair_loss(pol, s, st, 0, menu, obs, y)
    use = menu['permission'] & menu['legal'][...,None]
    risk = approve_loss(pol, s, st, 0, menu, detached(obs), y, use, menu['legal'].any(1))[0]
    route = immediate_loss(pol, s, st, 0, ref, menu, obs, y)[0]
    if not update:
        grad = torch.autograd.grad(route, pol.steps[0].approval.offset, allow_unused=True, retain_graph=True)[0]
        assert (grad is None) == pol.repair['isolate_risk']
    loss = .1 * (writer + .25*(risk + route))
    if not torch.isfinite(loss):
        raise FloatingPointError('Non-finite loss')
    (.5*loss).backward()
    if update%2:
        torch.nn.utils.clip_grad_norm_(params, .5, error_if_nonfinite=True)
        optim.step()
        optim.zero_grad(set_to_none=True)
    return [float(loss), float(diag.get('factor',0.))]


@torch.no_grad()
def opportunities(pol,s,y):
    st=start(s)
    menu=pol.menu(s,st,0)
    obs=pol.observe(s,st,0,menu,menu['legal'])
    shifts=obs['proposal']
    side=st['p']>=s['tau']
    reach=(margin(s,st).abs()<pol.steps[0].proposal.beta)&(s['p0']>0)&(s['p0']<1)
    crossed=(((st['z'][:,None]+shifts).sigmoid()>=s['tau'])!=side[:,None])&(shifts!=0)
    exists=(crossed&menu['permission']&menu['legal'][...,None]).any(1)
    prob=pol.steps[0].approval.before(s,st).sigmoid()
    result=[]
    for sl in (slice(4),slice(4,25)):
        for mask in (~side&y,side&~y,side&y,~side&~y):
            keep=mask&reach
            result.append(torch.stack([keep[:,sl].sum(),(keep&exists)[:,sl].sum(),
                                       ((prob-y.float()).square()*keep)[:,sl].sum()]).double())
    return torch.stack(result)


def main(root, dest, smoke):
    meta=json.loads((root/'manifest.json').read_bytes())
    pack=root/'deployment.pth'
    sha=file_sha256(pack)
    if (sha!='82abb772bdfae0cd6483f0e15359f6ad216730251d4e555ed4fad7b657b191b9' or
            meta['batch']!=15 or meta['accum']!=2 or meta['feature_cache'] or meta['smoke']):
        raise ValueError('Not the intended RGB snapshot')
    _,ds,test,splits,_=setup(meta['config'])
    seed=meta['seed']+812
    seed_all(seed)
    rng=random.Random(seed)
    fit=rng.sample(splits['base_only'],60 if smoke else 2400)
    held=rng.sample(splits['proposal'],30 if smoke else 1200)
    def sources(ids):
        return {prefix(ds.samples[i].file_name) for i in ids}
    if sources(fit)&sources(held) or (sources(fit)|sources(held))&sources(splits['C']):
        raise AssertionError('Overlapping fit and check groups')
    model,base,dep=restore(pack)
    start_hash=digest_state(base.state_dict())
    arms={k:make_arm(base,*v) for k,v in ARMS.items()}
    assert all(digest_state(p.state_dict())==start_hash for p,_,_ in arms.values())
    def batches(ds,ids):
        return loader(ds,ids,meta['training_config'],15,0 if smoke else 2,seed)
    def scene(b):
        return views(model,{'image':b['image'].cuda()},dep,True)
    seen,losses=[],{k:[] for k in arms}
    for i,b in enumerate(batches(ds,fit)):
        seen.extend(b['file_name'])
        s,y=scene(b),truth(b).cuda()
        cuda_rng=torch.cuda.get_rng_state()
        for k,(pol,optim,params) in arms.items():
            losses[k].append(train_one(pol,optim,params,s,y,dep['ref'],cuda_rng,i))
        del s
        if (i+1)%20==0:
            print('PILOT_FIT',len(seen),len(fit),torch.cuda.max_memory_reserved()//2**20,flush=True)
    if seen!=[ds.samples[i].file_name for i in fit]:
        raise AssertionError('Training order changed')
    policies={'frozen':base,**{k:v[0].eval().requires_grad_(False) for k,v in arms.items()}}
    weights={k:digest_state(p.state_dict()) for k,p in policies.items()}
    if len(set(weights.values()))!=len(policies) or weights['frozen']!=start_hash:
        raise AssertionError('Arms did not diverge or anchor changed')
    held_names=[]
    tables={k:0 for k in policies}
    for b in batches(ds,held):
        held_names.extend(b['file_name'])
        s,y=scene(b),truth(b).cuda().bool()
        for k,p in policies.items():
            tables[k]=tables[k]+opportunities(p,s,y)
        del s
    if held_names!=[ds.samples[i].file_name for i in held]:
        raise AssertionError('Check order changed')
    summary={k:v.cpu().tolist() for k,v in tables.items()}
    print('PILOT_CHECK',{k: [int(c[1]) for c in v] for k,v in summary.items()},flush=True)
    names,rows=[],[]
    with torch.no_grad():
        for b in batches(test,list(range(60 if smoke else 4572))):
            names.extend(b['file_name'])
            s=scene(b)
            row={'orig':s['p0'].cpu().numpy()}
            for k,p in policies.items():
                h,tr=p(s,dep['ref'])
                if k=='frozen':
                    row['p']=h['p'].cpu().numpy()
                for r in tr:
                    if (r['decision']['approved']&~r['ins']['permission']).any():
                        raise ValueError('Invalid grant')
                row[k]=(h['p']>=s['tau']).cpu().numpy()
                row[k+'_cost']=h['spent'].cpu().numpy()
                row[k+'_first']=(tr[0]['after']['p']>=s['tau']).cpu().numpy()
            row['y']=truth(b).bool().numpy()
            rows.append(row)
            del s,tr,h
            if len(names)%750==0:
                print('PILOT_TEST',len(names),flush=True)
    a={k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    with np.load(root/'test'/'best_replay.npz',allow_pickle=False) as gold:
        n=60 if smoke else 4572
        np.testing.assert_array_equal(names,gold['names'][:n])
        for k,j in [('orig','orig'),('p','p'),('y','y'),('frozen_cost','spent'),('frozen','b')]:
            np.testing.assert_array_equal(a[k],gold[j][:n])
        zero=a['orig']>=gold['tau']
    results={}
    for k in policies:
        cost=a[k+'_cost']
        if not np.isin(cost,[0,1,2]).all() or (a[k][cost==0]!=zero[cost==0]).any():
            raise ValueError('Unexpected payment')
        def encode(b):
            return base64.b64encode(zlib.compress(np.packbits(b^zero,axis=1).tobytes(),9)).decode('ascii')
        results[k]=dict(full=metrics(a['y'],a[k]),first=metrics(a['y'],a[k+'_first']),
                        full_bits=encode(a[k]),first_bits=encode(a[k+'_first']),
                        hist=np.bincount(cost,minlength=3).tolist())
    if file_sha256(pack)!=sha or weights!={k:digest_state(p.state_dict()) for k,p in policies.items()}:
        raise ValueError('Anchor or weights changed during inference')
    atomic(dest,dict(smoke=smoke,epoch=10,sha256=sha,source=source_id(),script=file_sha256(__file__),arms=ARMS,
        seed=seed,fit=len(fit),held=len(held),test=n,fit_hash=object_sha256(seen),held_hash=object_sha256(held_names),
        lr=.0004,updates=len(fit)//30,loss_mean={k:np.mean(v,axis=0).tolist() for k,v in losses.items()},
        weights=weights,diagnostic=summary,results=results,scope='Frozen task model and second step. First-step factual writer, '
        'approval and immediate router only. Diagnostic rows Act then Exp, FN FP TP TN, columns reachable/candidate/sum squared risk. '
        'Training-side checks are new to this adaptation but not to the original model. No feature cache. Test-selected model.'))
    print('PILOT_FINISH',{k:(v['full']['Act_mF1'],v['full']['Exp_mF1']) for k,v in results.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    if args.dest.exists():
        raise FileExistsError(args.dest)
    main(args.root,args.dest,args.smoke)
