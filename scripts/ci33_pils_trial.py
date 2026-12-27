"""Matched RGB screening of predicate-induced latent submodes. No test-side selection."""
import argparse
import copy
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
import ci33_pils as study
import ci33_mjs_trial as runner
from ci29_parent import SEED, prepare, read, sha, check
from ci33_moments import grammar


def degen(mod, h, s):
    # Compare the two readers in double precision; TF32 changes the reduction of 4 vs 12 queries.
    net = copy.deepcopy(h).double()
    m = net['detail']
    with torch.no_grad():
        for par in (m.dq, m.du, m.route):
            par.zero_()
    x = {k:v[:4].detach().double() for k,v in s.items() if isinstance(v, torch.Tensor)}
    for key in ('v', 'k', 'c', 'r', 'energy'):
        x[key].requires_grad_(True)
    x['live'] = study.routing.norm(m.aq + m.cond(x['c']))
    old = study.routing.read(mod, net, x, x['live'])
    new = study.read(mod, net, x)
    def flat(item):
        loc, aux, z, both = item
        return torch.cat([t.flatten() for t in (loc['energy'], loc['z'], aux['h'], aux['disc'], z, both)])
    a,b = flat(old), flat(new)
    diff = (a-b).abs().max()
    params = [x[k] for k in ('k', 'v', 'c', 'r', 'energy')] + [m.aq, m.aout, *m.cond.parameters(), *m.path.parameters()]
    ga,gb = [torch.autograd.grad(q.square().mean(), params, retain_graph=True) for q in (a,b)]
    err = max(float((u-v).abs().max()) for u,v in zip(ga,gb))
    check(float(diff)<1.e-6 and err<1.e-6, 'Degenerate reader')
    return dict(forward=float(diff), backward=err)


def prepare_donors(p, labels):
    from fate_oia.engine.train_ci26 import shuffled
    target, stats = study.donors(labels, np.asarray(p.groups)[p.fit])
    check(all(0 < x['changed'] <= x['swapped'] for x in stats), 'Unchanged sham')
    index = {j:i for i,j in enumerate(p.fit)}
    p.orders = [np.array([index[j] for j in shuffled(p.fit, SEED+e+1)]) for e in range(4)]
    p.aux_source = torch.as_tensor(target, dtype=torch.float32, device='cuda')
    p.original = torch.as_tensor(labels, dtype=torch.float32, device='cuda')
    return stats


def assign(p, b, t):
    from fate_oia.engine.ci26_base import truth
    e,j = divmod(t-1, runner.STEPS)
    idx = p.orders[e][30*j:30*(j+1)]
    check(torch.equal(p.original[idx], truth(b).cuda()), 'Donor row mismatch')
    u = p.aux_source[idx]
    p.source_y = torch.cat((u, u[:,study.dual.FLIP]))


def smoke_test(p, nets, identity):
    from fate_oia.engine.ci26_base import OrderedImages
    opt = torch.optim.AdamW(nets.parameters(), lr=.00075, weight_decay=.03)
    ids = [p.fit[j] for j in p.orders[1][:30]]
    b = next(iter(OrderedImages(p.ds,p.cfg,30,1,SEED).order(ids)))
    g = np.unique(p.groups, return_inverse=True)[1].reshape(-1)[ids]
    raw = runner.encode(p, b['image'].cuda())
    with torch.no_grad():
        s = study.routing.extract(p.mod, nets['original'], raw, False)
    parity = degen(p.mod,nets['pils'],s)
    del s, raw
    for t in (1,390):
        loss, info, _, _ = runner.step(p,nets,opt,b,g,t,True)
        check(torch.isfinite(loss).all() and set(info)==set(study.ARMS), 'Smoke arms')
        if t == 1:
            check(len(set(loss.tolist())) == 1, 'Warmup')
    check(info['capacity']['split']==0 and all(info[k]['split']>0 and info[k]['kv']>0 for k in study.ARMS[2:]), 'Aux path')
    check(info['pils']['coverage']==info['source']['coverage'], 'Mask drift')
    print('TRAIN_OK',identity,parity,info,torch.cuda.max_memory_reserved()//2**20,flush=True)


@torch.no_grad()
def evaluate(p, nets, root, m):
    from fate_oia.engine.ci26_base import OrderedImages, log, truth
    from fate_oia.engine.ci27_replay import atomic_npz
    from fate_oia.engine.train_ci26 import check_batch_names
    loader = OrderedImages(p.eval_ds,p.cfg,30,3,SEED+1)
    nets.eval()
    record = {}
    def add(key, t):
        record.setdefault(key,[]).append(torch.stack(t.chunk(2),1).cpu().numpy())
    pos = 0
    for b in loader.order(p.outer):
        n = check_batch_names([b],p.names,pos)
        check(np.array_equal(truth(b).numpy(),p.y[pos:pos+n]), 'Label mismatch')
        raw = runner.encode(p,b['image'].cuda(non_blocking=True))
        for k,h in nets.items():
            s = study.routing.extract(p.mod,h,raw,False)
            loc,aux,_,_ = study.read(p.mod,h,s)
            check((aux['aa'].gt(0).sum(-1)==96).all() and (s['ar'].gt(0).sum(-1)==48).all(), 'Budget')
            add(k+'_views',loc['z'])
            add(k+'_energy',loc['energy'])
            if k == 'original':
                add('field',s['field']['z'][:,:4])
                add('static',study.read(p.mod,h,s,'static')[0]['z'][:,:4])
                continue
            a = aux['aa'].gt(0)
            hit = (a & a.roll(1,2)).sum(-1)
            add(k+'_jaccard',hit.float()/(192-hit))
            add(k+'_union',a.any(2).sum(-1).short())
            add(k+'_prob',aux['prob'])
            add(k+'_evidence',aux['evidence'])
            add(k+'_prior_energy',s['energy'])
            if k == 'pils':
                for mode in ('uniform','rotate','static'):
                    changed = study.read(p.mod,h,s,mode)[0]['z']
                    check(torch.equal(changed[:,4:],loc['z'][:,4:]), 'Changed local reason')
                    add('pils_'+mode,changed[:,:4])
        pos += n
        if pos==n or pos%900==0 or pos==len(p.outer):
            log(root,'eval',n=pos)
    check(pos==3124,'Coverage')
    out = {k:np.concatenate(v) for k,v in record.items()}
    with np.load('../ci29_ci33fine01/pred.npz',allow_pickle=False) as parent:
        for i,key in enumerate(('paired_native','paired_flip')):
            np.testing.assert_array_equal(out['original_views'][:,i],parent[key])
    scores = {}
    for k,h in nets.items():
        f=h['field']
        w=(f.signs*F.softplus(f.factor)).cpu().numpy()
        out[k+'_edges']=w
        spec=dict(prior=m['prior'],groups=m['groups'],mirror=.25,reflect=runner.dec.PI.tolist(),tau=m['tau'],edges=w.tolist())
        v=out[k+'_views']
        prob=runner.dec.sigmoid(runner.axis.read(v[:,0],v[:,1],spec))
        bits=prob>=p.tau
        scores[k]=runner.audit.evaluate(p.y.astype(bool),bits,prob,bits)['f1']
    digest=atomic_npz(root/'pred.npz',names=np.asarray(p.names),y=p.y.astype(bool),tau=p.tau,
                      states=f.states.cpu().numpy(),**out)
    return scores,digest


def run(root,resume,smoke):
    from fate_oia.engine.ci26_base import log,atomic,digest_state,object_sha256
    from fate_oia.engine.train_ci26 import verify_space
    p=prepare('pilot')
    ref=study.old.fresh(p)['paired']
    nets=study.build(ref)
    split=[p.fit,p.cal,p.outer]
    g=[set(np.asarray(p.groups)[s]) for s in split]
    check([len(s) for s in split]==[11646,1312,3124] and not (g[0]&g[1] or g[1]&g[2] or g[2]&g[0]),'Splits')
    labels=np.asarray([p.ds.samples[i].action+p.ds.samples[i].reason for i in p.fit],bool)
    stats=prepare_donors(p, labels)
    shared=set(ref.state_dict())
    initial={k:digest_state({key:v for key,v in h.state_dict().items() if key in shared}) for k,h in nets.items()}
    full={k:digest_state(h.state_dict()) for k,h in nets.items()}
    check(len(set(initial.values()))==1 and len({full[k] for k in study.ARMS[1:]})==1,'Initial mismatch')
    m=dict(plan=study.PLAN,seed=SEED,arms=list(nets),initial=initial,extended=full,public=p.public,donors=stats,
           source={f.name:sha(f) for f in sorted(Path(__file__).parent.glob('*.py'))},
           split=[object_sha256(s) for s in split],fit=len(p.fit),outer=len(p.outer),uses_test=False,
           feature_cache=False,task_init='fresh',tau=p.tau.tolist(),prior=ref['field'].prior.tolist(),groups=grammar(labels)[:2],
           parameters={k:sum(v.numel() for v in h.parameters()) for k,h in nets.items()})
    m['identity']=object_sha256(m)
    previous,step=runner.study,runner.step
    def matched(p,nets,opt,b,g,t,probe):
        if t>runner.STEPS:
            assign(p,b,t)
        return step(p,nets,opt,b,g,t,probe)
    try:
        runner.study,runner.step=study,matched
        if smoke:
            return smoke_test(p,nets,m['identity'])
        if resume:
            check(read(root/'manifest.json')==m,'Resume mismatch')
        else:
            atomic(root/'manifest.json',m)
        log(root,'init',identity=m['identity'],free_mib=verify_space(root,p.opt))
        runner.train(p,nets,root,m['identity'],resume,False)
    finally:
        runner.study,runner.step=previous,step
    trained={k:digest_state(v.state_dict()) for k,v in nets.items()}
    check(trained['original']==runner.PARENT,'Training drift')
    scores,digest=evaluate(p,nets,root,m)
    check(all(trained[k]==digest_state(v.state_dict()) for k,v in nets.items()) and digest_state(p.backbone.state_dict())==p.public,'Drift')
    atomic(root/'COMPLETE.json',dict(identity=m['identity'],n=3124,steps=runner.TOTAL,exact=True,scores=scores,trained=trained,
        checkpoint=sha(root/'last.pth'),files={'pred.npz':digest,'gradients.json':sha(root/'gradients.json'),
                                              'alignment.json':sha(root/'alignment.json')}))
    log(root,'complete',scores=scores,digest=digest)


if __name__=='__main__':
    import msvcrt
    from fate_oia.engine.ci26_base import log
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--resume',action='store_true')
    ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args()
    if args.smoke:
        run(**vars(args))
    else:
        args.root.mkdir(exist_ok=args.resume)
        check(not (args.root/'COMPLETE.json').exists(),'Completed')
        with (args.root/'lock').open('a+b') as lock:
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            try:
                run(**vars(args))
            except Exception as exc:
                log(args.root,'failed',message=str(exc)[:420])
                raise
            finally:
                lock.seek(0)
                msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)
