"""From-initialization training-only experiment, isolated heads, one RGB trunk pass."""
import argparse
import math
from pathlib import Path
import numpy as np
import torch

import ci29_parent as parent
from ci29_parent import read, check, sha, SEED
import ci30_predicate as dec
import ci30_audit as audit
import ci33_axis as axis
import ci33_increment as method
from ci33_trial import encode, STEPS, TOTAL
from ci33_moments import grammar


def step(p, nets, opt, batch, groups, t, probe):
    from fate_oia.engine.ci26_base import truth
    y = truth(batch).cuda(); y = torch.cat((y, y[:, method.dual.FLIP]))
    raw = encode(p, batch['image'].cuda(non_blocking=True))
    g = torch.as_tensor(groups, device='cuda').repeat(2)
    ratio = t/TOTAL
    lr = .00075*min(1., ratio/.08)*(.55+.45*math.cos(math.pi*max(0., ratio-.08)/.92))
    opt.param_groups[0]['lr'] = lr; opt.zero_grad(set_to_none=True)
    losses = []; info = {}; counts = None; gradients = {}
    for arm, h in nets.items():
        f = h['field']
        if t <= STEPS:
            loss = method.dual.task(p.mod, f(raw), y, f.prior)
        else:
            loss, d, counts = method.objective(p, h, raw, y, g, arm, t, probe)
            if d:
                info[arm] = d
        loss.backward(); r = [*f.r.parameters(), f.bias]; skip = {id(v) for v in r}
        blocks = [[v for v in f.parameters() if id(v) not in skip], r]
        if t > STEPS:
            blocks.append(list(h['detail'].parameters()))
            if probe and arm != 'original':
                gradients[arm] = torch.cat([x.grad.detach().flatten() for x in h['detail'].cond.parameters()])
        for block in blocks:
            torch.nn.utils.clip_grad_norm_(block, 1., error_if_nonfinite=True)
        losses.append(loss.detach())
    if gradients:
        extra = gradients['increment']-gradients['anchor']
        check(extra.norm() > 0 and gradients['anchor'].norm() > 0, 'Inactive increment')
        info['increment']['relative_to_task'] = float(extra.norm()/gradients['anchor'].norm())
        for alt in ('literal','other_action'):
            delta = (gradients[alt]-gradients['increment']).norm()
            check(delta > 0, 'Indistinguishable query gradients: '+alt)
            info['increment']['relative_to_'+alt] = float(delta/extra.norm())
    opt.step()
    return torch.stack(losses), info, counts, lr


def train(p, nets, root, identity, resume, smoke):
    from fate_oia.engine.ci26_base import OrderedImages, log, load, atomic, digest_state, object_sha256
    from fate_oia.engine.train_ci26 import verify_space, shuffled, check_batch_names
    opt = torch.optim.AdamW(nets.parameters(), lr=.00075, weight_decay=.03)
    path = root/'last.pth'; start = 0
    counts = torch.zeros(25, device='cuda', dtype=torch.float64)
    if resume and path.exists():
        ck = load(path); start = ck['step']
        check(ck['identity'] == identity and 0 < start <= TOTAL, 'Wrong optimizer journal')
        nets.load_state_dict(ck['nets']); opt.load_state_dict(ck['opt']); counts.copy_(ck['counts']); del ck
        log(root, 'resume', step=start)
    gid = np.unique(p.groups, return_inverse=True)[1].reshape(-1)
    loader = OrderedImages(p.ds, p.cfg, 30, 1 if smoke else 4, SEED)
    if smoke:
        b = next(iter(loader.order(p.fit[:30])))
        z, info, _, _ = step(p, nets, opt, b, gid[p.fit[:30]], STEPS+1, True)
        check(torch.isfinite(z).all() and set(info) == set(nets), 'Smoke failure')
        print('INCREMENT_OK', identity, info, torch.cuda.max_memory_reserved()//2**20, flush=True)
        return
    for e in range(start//STEPS, 4):
        order = shuffled(p.fit, SEED+e+1); names = [p.ds.samples[i].file_name for i in order]
        check(len(set(order)) == len(order) == 11646 and not set(names)&set(p.names), 'Fit membership')
        offset = max(0, start-e*STEPS); pos = offset*30; nets.train()
        for j, b in enumerate(loader.order(order[pos:]), offset):
            n = check_batch_names([b], names, pos); t = e*STEPS+j+1
            val, info, c, lr = step(p, nets, opt, b, gid[order[pos:pos+n]], t, t == STEPS+1)
            if c is not None:
                counts += c
            if info:
                atomic(root/'gradients.json', info)
            pos += n
            if j == 0 or t%100 == 0 or pos == len(order):
                values = val.tolist()
                check(np.isfinite(values).all() and (e > 0 or len(set(values)) == 1), 'Non-identical warmup')
                log(root, 'update', epoch=e+1, step=t, n=pos, objective=values, lr=lr,
                    peak_mib=torch.cuda.max_memory_reserved()//2**20)
            if t%100 == 0 or pos == len(order):
                verify_space(root, p.opt)
                atomic(path, dict(identity=identity, step=t, nets=nets.state_dict(), opt=opt.state_dict(), counts=counts))
        check(pos == len(order), 'Incomplete epoch')
        log(root, 'coverage', epoch=e+1, n=pos, step=t, order=object_sha256(order), pairs=counts.tolist())
    ck = load(path)
    check(ck['step'] == TOTAL and digest_state(ck['nets']) == digest_state(nets.state_dict()), 'Checkpoint')
    nets.load_state_dict(ck['nets'])
    check(counts.min() > 0 and all(int(nets[a]['detail'].batches) == TOTAL-STEPS for a in method.ARMS[1:]),
          'Incomplete anchor or ranking coverage')


@torch.no_grad()
def evaluate(root, p, nets, meta):
    from fate_oia.engine.ci26_base import OrderedImages, log, truth
    from fate_oia.engine.ci27_replay import atomic_npz
    from fate_oia.engine.train_ci26 import check_batch_names
    loader = OrderedImages(p.eval_ds, p.cfg, 30, 3, SEED+1); nets.eval(); pos = 0; record = {}
    gid = np.unique(p.groups, return_inverse=True)[1].reshape(-1)
    def add(k, v):
        record.setdefault(k, []).append(torch.stack(v.chunk(2), 1).cpu().numpy())
    for batch in loader.order(p.outer):
        n = check_batch_names([batch], p.names, pos)
        check(np.array_equal(truth(batch).numpy(), p.y[pos:pos+n]), 'Output order')
        raw = encode(p, batch['image'].cuda(non_blocking=True))
        group = torch.as_tensor(gid[p.outer[pos:pos+n]], device='cuda')
        for arm, h in nets.items():
            s = method.extract(p.mod, h, raw, False)
            live, aux, _, _ = method.read(p.mod, h, s, s['live'])
            add(arm+'_views', live['z'])
            q, _, valid, idx = method.cross_query(h['detail'], s, group, SEED+pos, False)
            check(valid.all() and (group[idx[:n]] != group[:, None]).all(), 'Unmatched controls')
            check(torch.equal(idx[n:], idx[:n, method.PI]+n), 'Mirror donor mismatch')
            check((aux['aa'].gt(0).sum(-1)==96).all() and (s['ar'].gt(0).sum(-1)==48).all(), 'Read budget')
            if arm == 'original':
                base_donor = idx
                record.setdefault('donor', []).append(idx[:n].cpu().numpy()+pos)
                record.setdefault('donor_flip', []).append(idx[n:].cpu().numpy()-n+pos)
                exact = method.old.predict(p.mod, h, raw, 'paired')[1]['z']
                check(torch.equal(exact, live['z']), 'Original drift')
            else:
                check(torch.equal(idx, base_donor), 'Different control images across arms')
            for key, query in [('static', s['static']), ('same', q), ('swap', s['swap'])]:
                alt, b, _, _ = method.read(p.mod, h, s, query)
                check(torch.equal(live['z'][:, 4:], alt['z'][:, 4:]), 'Scorer drift')
                check((b['aa'].gt(0).sum(-1)==96).all(), 'Intervention budget')
                add(arm+'_'+key, alt['z'][:, :4])
                common = ((aux['aa'] > 0)&(b['aa'] > 0)).sum(-1).byte()
                add(arm+'_'+key+'_common', common)
                add(arm+'_'+key+'_tv', (.5*(aux['aa']-b['aa']).abs().sum(-1)).half())
                add(arm+'_'+key+'_cos', torch.nn.functional.cosine_similarity(s['live'], query, dim=-1).half())
        pos += n; del raw
        if pos == n or pos%900 == 0 or pos == len(p.outer):
            log(root, 'eval', n=pos)
    check(pos == len(p.names) == 3124, 'Missing evaluation rows')
    out = {k:np.concatenate(v) for k, v in record.items()}; y = p.y.astype(bool); scores = {}
    for arm, h in nets.items():
        f = h['field']; v = out[arm+'_views']; w = (f.signs*torch.nn.functional.softplus(f.factor)).cpu().numpy()
        out[arm+'_edges'] = w
        if arm != 'original':
            out[arm+'_gate'] = (.5*h['detail'].alpha.sigmoid()).flatten().cpu().numpy()
        spec = dict(prior=meta['prior'], groups=meta['groups'], tau=meta['tau'], mirror=.25,
                    reflect=dec.PI.tolist(), edges=w.tolist())
        for key in ('live', 'static', 'same', 'swap'):
            views = v.copy()
            if key != 'live':
                views[:, :, :4] = out[arm+'_'+key]
            z = axis.read(views[:, 0], views[:, 1], spec)
            prob = dec.sigmoid(z); bits = prob >= p.tau
            scores[arm+'_'+key] = audit.evaluate(y, bits, prob, bits)['f1']
            if key == 'live':
                raw = axis.read(views[:, 0], views[:, 1], spec, 'off')
                a = dec.sigmoid(raw); scores[arm+'_no_kl'] = audit.evaluate(y, a >= p.tau, a, a >= p.tau)['f1']
    digest = atomic_npz(root/'pred.npz', names=np.asarray(p.names), y=y, tau=p.tau, **out)
    return scores, digest


def run(root, smoke, resume):
    from fate_oia.engine.ci26_base import log, atomic, digest_state, object_sha256
    from fate_oia.engine.train_ci26 import verify_space
    p = parent.prepare('pilot'); nets = method.build(method.old.fresh(p)['paired'])
    check(not set(np.array(p.groups)[p.fit])&set(np.array(p.groups)[p.outer]), 'Source overlap')
    labels = np.asarray([p.ds.samples[i].action+p.ds.samples[i].reason for i in p.fit], bool)
    initial = {k:digest_state(v.state_dict()) for k,v in nets.items()}
    check(len(set(list(initial.values())[1:])) == 1, 'Unpaired initialization')
    m = dict(plan=method.PLAN, primary='increment', seed=SEED, arms=list(nets), initial=initial,
             source={f.name:sha(f) for f in sorted(Path(__file__).parent.glob('*.py'))},
             public=p.public, split=[object_sha256(s) for s in (p.fit,p.cal,p.outer)],
             fit=len(p.fit), outer=len(p.outer), uses_test=False, feature_cache=False, task_init='fresh',
             tau=p.tau.tolist(), prior=((labels.sum(0)+1)/(1.*len(labels)+2)).astype('float32').tolist(),
             groups=grammar(labels)[:2], params={k:sum(x.numel() for x in v.parameters() if x.requires_grad) for k,v in nets.items()})
    m['identity'] = object_sha256(m)
    if smoke:
        return train(p, nets, root, m['identity'], False, True)
    if resume:
        check(read(root/'manifest.json') == m, 'Resume mismatch')
    else:
        atomic(root/'manifest.json', m)
    log(root, 'init', identity=m['identity'], free_mib=verify_space(root, p.opt))
    train(p, nets, root, m['identity'], resume, False)
    trained = {k:digest_state(v.state_dict()) for k,v in nets.items()}
    scores, digest = evaluate(root, p, nets, m)
    check(all(trained[k] == digest_state(v.state_dict()) for k,v in nets.items()) and
          digest_state(p.backbone.state_dict()) == p.public, 'Evaluation drift')
    atomic(root/'COMPLETE.json', dict(identity=m['identity'], n=3124, steps=TOTAL, exact=True,
           scores=scores, trained=trained, checkpoint=sha(root/'last.pth'),
           files={'pred.npz':digest, 'gradients.json':sha(root/'gradients.json')}))
    log(root, 'complete', scores=scores, digest=digest)


if __name__ == '__main__':
    import msvcrt
    from fate_oia.engine.ci26_base import log
    ap = argparse.ArgumentParser(); ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--resume', action='store_true'); ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    if args.smoke:
        run(**vars(args))
    else:
        args.root.mkdir(exist_ok=args.resume); check(not (args.root/'COMPLETE.json').exists(), 'Already done')
        with (args.root/'lock').open('a+b') as lock:
            lock.seek(0); msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            try:
                run(**vars(args))
            except Exception as exc:
                log(args.root, 'failed', message=str(exc)[:420]); raise
            finally:
                lock.seek(0); msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
