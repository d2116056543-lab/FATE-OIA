"""Predicate-supervised visual submodes, with same-capacity and alignment controls."""
import copy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import ci33_witness as old
import ci33_increment as routing
import ci33_dual as dual
from ci29_parent import check


ARMS = ('original', 'capacity', 'sham', 'source', 'pils')
PLAN = dict(parent=old.PLAN, arms=list(ARMS), modes=3, query_std=.002, visual_tau=1.,
            em_tau=.5, auxiliary=.25, balance=.05, first_step=390, epoch=4,
            seed=334801, weight='sqrt negative/positive clipped [1,8], normalized active BCE',
            source='within fit/action value/count; cyclic prefix derangement, keep infeasible buckets',
            primary='pils', quota=[10, 1], min_direction=-3, min_reason=.5055,
            matched_tp=5, p=.05, common_net=15, max_rate_effect=.0015,
            require='both macro gains, support/restriction AP nondecrease, both lateral strata nonnegative')


def donors(y, prefixes):
    """One permutation per action, before reflection; never sample from calibration or test."""
    y = np.asarray(y, dtype=bool)
    prefixes = np.asarray(prefixes)
    rng = np.random.default_rng(PLAN['seed'])
    out = y.copy()
    stats = []
    for j in range(4):
        cols = 4 + np.flatnonzero(np.asarray(old.OWNER) == j)
        count = y[:, cols].sum(1)
        ix = np.arange(len(y))
        bucket = 10*y[:, j] + count
        for key in np.unique(bucket[count > 0]):
            ids = rng.permutation(np.flatnonzero(bucket == key))
            ids = ids[np.argsort(prefixes[ids], kind='stable')]
            d = np.unique(prefixes[ids], return_counts=True)[1].max()
            if 2*d <= len(ids):
                ix[ids] = np.roll(ids, rng.integers(d, len(ids)-d+1))
        moved = ix != np.arange(len(y))
        check(np.all(prefixes[ix[moved]] != prefixes[moved]) and np.array_equal(bucket[ix], bucket), 'Donor leak')
        check(np.array_equal(np.sort(ix), np.arange(len(y))), 'Non-bijective donor')
        out[:, cols] = y[ix][:, cols]
        stats.append(dict(eligible=int((count > 0).sum()), swapped=int(moved.sum()),
                          changed=int(np.any(out[:, cols] != y[:, cols], axis=1).sum())))
    check(np.array_equal(y.sum(0), out.sum(0)), 'Frequency drift')
    return out, stats


def attach(m):
    gen = torch.Generator().manual_seed(PLAN['seed'])
    delta = torch.randn((4, 3, 128), generator=gen)
    m.dq = nn.Parameter(((delta-delta.mean(1, keepdim=True))*PLAN['query_std']).to(m.aq))
    m.du = nn.Parameter(torch.zeros_like(m.dq))
    m.route = nn.Parameter(torch.zeros_like(m.dq))
    q = torch.linalg.qr(torch.randn((128, 63), generator=gen), mode='reduced')[0]
    m.prototype = nn.Parameter(q.T.contiguous().reshape(21, 3, 128).to(m.aq))
    m.intercept = nn.Parameter(m.aq.new_zeros((21, 3)))


def build(ref):
    nets = nn.ModuleDict({k:copy.deepcopy(ref) for k in ARMS})
    for k in ARMS[1:]:
        attach(nets[k]['detail'])
    return nets


def retrieve(m, s, base):
    q = routing.norm(base[:, :, None] + m.dq)
    h, a = old.read(q.flatten(1, 2), s['k'], s['v'], 96)
    h = h.unflatten(1, (4, 3))
    logits = (h*m.route).sum(-1)/PLAN['visual_tau']
    return h, a.unflatten(1, (4, 3)), logits


def mix(x, prob):
    # Anchor the sum so that identical experts reproduce their common value exactly.
    while prob.ndim < x.ndim:
        prob = prob.unsqueeze(-1)
    return x[:, :, 0] + ((x-x[:, :, :1])*prob).sum(2)


def read(mod, head, s, mode='live'):
    m, f, c = head['detail'], head['field'], s['c']
    if not hasattr(m, 'dq'):
        return routing.read(mod, head, s, s['static' if mode == 'static' else 'live'])
    context = torch.zeros_like(c) if mode == 'static' else c
    h, aa, router = retrieve(m, s, m.aq + m.cond(context))
    prob = router.softmax(-1)
    if mode == 'uniform':
        prob = torch.full_like(prob, 1/3)
    elif mode == 'rotate':
        prob = prob.roll(1, -1)
    direct = m.path[0](h)
    gated = m.path[2](h*m.path[3](c).tanh().unsqueeze(2))
    def delta(x):
        return (F.gelu(routing.norm(x))*m.aout[:, None]).sum(-1)
    evidence = delta(direct + m.path[1](c).unsqueeze(2) + gated) + (h*m.du).sum(-1)
    change = mix(evidence, prob)
    energy = s['energy'] + change @ f.states.T
    local = dict(z=torch.cat((mod.addon.marginal(energy, f.states), s['r']), 1), energy=energy)
    both = dual.joint(head, local['z'], None)
    z = torch.cat((old.action_mix(local['z'][:, :4]), both[:, 4:]), 1)
    aux = dict(h=mix(h, prob), aa=aa, c=c, disc=mix(delta(direct), prob), prob=prob, evidence=evidence)
    return local, aux, z, both


def auxiliary(m, s, y, prior, arm):
    # This branch can only read visual K,V. Never expose field logits or condition vectors.
    visual, _, logits = retrieve(m, s, m.aq.expand(len(y), -1, -1))
    p = logits.softmax(-1).mean(0)
    bal = (p*(3*p).clamp_min(1.e-12).log()).sum()
    if arm == 'capacity':
        zero = logits.new_zeros(())
        return zero, bal, zero
    owner = old.mapping('wrong' if arm == 'sham' else 'paired', y.device)
    index = F.one_hot(owner, 4).T.to(y)
    target = y[:, 4:]
    prediction = (routing.norm(visual)[:, owner]*m.prototype).sum(-1) + m.intercept
    weight = ((1-prior[4:])/prior[4:]).sqrt().clamp(1., 8.)
    scale = 1 + target*(weight-1)
    bce = F.binary_cross_entropy_with_logits(prediction, target.unsqueeze(-1).expand_as(prediction), reduction='none')
    cost = (index @ (bce*scale.unsqueeze(-1))) / (index @ scale.unsqueeze(-1))
    mask = ((target @ index.T) > 0).to(logits)
    tau = PLAN['em_tau']
    val = -tau*torch.logsumexp(logits.log_softmax(-1)-cost/tau, -1)
    return (val*mask).sum()/mask.sum().clamp_min(1), bal, mask.mean()


def objective(p, h, raw, y, g, k, active, probe):
    if not active or k == 'original':
        loss, info, counts = old.objective(p, h, raw, y, g, 'paired', active, active and probe)
        if probe and not active:
            info = dict(active=False, loss=float(loss.detach()))
        return loss, info, counts
    m = h['detail']
    s = routing.extract(p.mod, h, raw, False)
    branch = read(p.mod, h, s)
    loc, aux, z, _ = branch
    prior = h['field'].prior
    final = 4.*dual.balanced(F.binary_cross_entropy_with_logits(z, y, reduction='none'))+.2*dual.ranking(z, y, g)
    terms, counts = old.pair_terms(y, g, s['field'], loc, z, aux, 'paired')
    main = dual.task(p.mod, s['field'], y, prior) + dual.task(p.mod, loc, y, prior, s['field']['z'].detach())
    main = main + .5*final + sum(w*t for w,t in zip(old.PLAN['weight'][1:], terms))
    target = p.source_y if k == 'source' else y
    loss, bal, coverage = auxiliary(m, s, target, prior, k)
    info = {}
    if probe:
        def grad(x, w):
            return torch.autograd.grad(x, w, retain_graph=True)[0].detach()
        if k != 'capacity':
            blocked = torch.autograd.grad(loss, (s['c'], s['hr'], s['field']['z']), retain_graph=True, allow_unused=True)
            check(all(t is None for t in blocked), 'Prediction shortcut')
            q = grad(loss, m.dq)
            split = (q-q.mean(1, keepdim=True)).norm()
            kv = grad(loss, m.kv.weight).norm()
        else:
            split = kv = loss
        main_grad = grad(main, m.dq).norm()
        info = dict(loss=float(loss.detach()), balance=float(bal.detach()), coverage=float(coverage),
                    split=float(split), kv=float(kv), main=float(main_grad),
                    relative=float(.25*split/main_grad.clamp_min(1.e-12)),
                    delta=float((m.dq.detach()-m.dq.detach().mean(1, keepdim=True)).norm()))
    return main + PLAN['auxiliary']*loss + PLAN['balance']*bal, info, counts.detach()
