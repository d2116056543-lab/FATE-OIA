"""Only completed reads receive value supervision. Never use live labels in routing."""
from __future__ import annotations

import torch
from torch.nn import functional as F

from fate_oia.models.ci26_scene import coarse, take
from fate_oia.models.ci27_evidence import equal_task, utility


def sample(score, epsilon):
    valid = score.isfinite()
    greedy = F.one_hot(score.argmax(1), score.shape[1]).float()
    prob = epsilon * valid.float() / valid.sum(1, keepdim=True) + (1.-epsilon) * greedy
    choice = torch.multinomial(prob, 1).flatten()
    return choice, take(prob, choice)


def pair_loss(q, err, s):
    # Same-label, same-side, similar-margin pairs. No per-class resampling of the BCE.
    side = s['b']
    margin = s['margin']
    valid = ((side[:, None] == side[None]) & (err[:, None] > err[None]) &
             ((margin[:, None]-margin[None]).abs() <= .25))
    loss = F.softplus(q[None] - q[:, None])
    return (loss*valid).sum() / valid.sum().clamp_min(1)


def spatial_loss(model, s, structured):
    observed = (structured['predicate_map_mask'] > 0) & (structured['predicate_target'] > 0)
    maps = coarse(structured['predicate_map_target'].float()) * observed[..., None]
    targets = model.positive @ maps
    valid = targets.sum(-1) > 0
    targets = F.normalize(targets, p=1, dim=-1)
    masses = F.normalize(s['mass'][:, :21], p=1, dim=-1)
    loss = -(targets * masses.clamp_min(1e-9).log()).sum(-1)
    return (loss * valid).sum() / valid.sum().clamp_min(1)


def values(logits, err, b, ref):
    # With a single joint decision, recompute the whole expected confusion change for each task.
    # Denominators and F values come from this primary's train-only calibration split.
    with torch.no_grad():
        accept = utility(b[:, None], logits.sigmoid(), ref) > 0
        change = accept.float() * (1.-2.*b[:, None].float())
        y = torch.where(b, 1.-err, err)[:, None]
        numer = 2.*y*change
        per_class = (numer-ref['f']*change)/(ref['den']+change).clamp_min(1.)
        components = []
        for i, sl in enumerate((slice(4),slice(4,25))):
            total = change[..., sl].sum(2)
            d = (ref['total'][i]+total).clamp_min(1.)
            micro = (numer[...,sl].sum(2) - ref['overall'][sl.start or 0]*total)/d
            components.append(.8*per_class[...,sl].mean(2)+.2*micro)
        score = torch.stack(components, -1)*ref['n']
        nll = F.binary_cross_entropy_with_logits(logits, err[:,None].expand_as(logits), reduction='none')
        # Empty is a state-only hypothetical decoder for information value, never an actual free edit.
        loggain = equal_task(nll[:, :1]-nll)
        return score, loggain


def train_loss(model, s, y, ref, structured, epoch, update, fee=.0025, epsilon=None):
    y = y.detach().float()
    err = ((y > .5) != s['b']).float()
    ramp = max(0., min(1., (epoch-1)/3))
    explore = 1.-.8*ramp if epsilon is None else epsilon
    a, pa = sample(s['first'].detach(), explore)
    full = torch.ones_like(a, dtype=torch.bool)
    obs_a, _ = model.acquire(s, a, full)
    variant = ('both', 'contrast', 'both', 'common')[update % 4]
    xa = model.content(obs_a, variant)
    pre, live = model.second(s, a, xa)
    behaviour = pre if update % 3 == 0 else live
    b, pb = sample(behaviour.detach(), explore)
    obs_b, _ = model.acquire(s, b, full)
    z = model.audit_logits(s, a, b, xa, model.content(obs_b, variant))
    base = equal_task(F.binary_cross_entropy_with_logits(s['z0'], err, reduction='none')).mean()
    evidence = equal_task(F.binary_cross_entropy_with_logits(z[:,1:], err[:,None].expand_as(z[:,1:]),
                                                            reduction='none')).mean()
    rank = pair_loss(z[:, 3], err, s)
    semantic = F.binary_cross_entropy_with_logits(s['named'], y[:, 4:])
    spatial = spatial_loss(model, s, structured)
    score, improvement = values(z.detach(), err, s['b'], ref)
    # At STOP the actual primary has made no flips. The second label charges only the incremental gain.
    delta = score.mean(-1) + .2 * improvement
    second_target = delta[:, 3] - delta[:, 1]
    future = (live.detach().amax(1) - fee).clamp_min(0.)
    first_target = delta[:, 1] + (future if epoch > 1 else 0.)
    first_loss = F.mse_loss(take(s['first'], a), first_target)
    next_loss = F.mse_loss(take(pre, b), second_target) + F.mse_loss(take(live, b), second_target)
    route = first_loss + next_loss
    total = base + evidence + .03*rank + .05*semantic + .02*spatial + (.02+.08*ramp)*route
    stats = dict(base=base, evidence=evidence, rank=rank, named=semantic, spatial=spatial,
                 first=first_loss, second=next_loss, exploration=base.new_tensor(explore),
                 propensity=(pa*pb).mean(), feedback_change=(pre.argmax(1)!=live.argmax(1)).float().mean(),
                 log_gain=improvement[:,3].mean(), interaction=(improvement[:,3]-improvement[:,1]-improvement[:,2]).mean())
    return total, {k:v.detach() for k,v in stats.items()}, (a, b, pa, pb)
