"""Early joint acquisition. Labels supervise outcomes, never prefix actions."""
import torch
from torch.nn import functional as F

from fate_oia.engine import ci26_learn as train
from fate_oia.engine.ci26_locked import displaced, rank_locked
from fate_oia.engine.ci26_losses import masked_mean
from fate_oia.models.ci26_policy import choose, margin, start, take
from fate_oia.models.ci26_repair import valid_channels


def crossing_risk(delta, distance, truth, permission, beta, temperature):
    """Regret relative to keeping the current decision, not to sigmoid(z)=truth."""
    side = distance >= 0
    wrong = (side != truth.bool())[:, None]
    toward = (1 - 2 * side.float())[:, None] * delta
    gap = distance.abs()[:, None]
    # Repairs should cross with headroom. Correct decisions need no larger margin.
    # At the reachable limit the two targets are clipped to a feasible interval.
    buffer = (beta - gap).clamp(0, temperature)
    target = torch.where(wrong, gap + buffer, (gap - temperature).clamp_min(0))
    miss = torch.where(wrong, target - toward, toward - target)
    risk = F.smooth_l1_loss(miss.relu(), torch.zeros_like(delta), beta=temperature, reduction='none')
    eligible = permission & (gap < beta)
    # One marginal vote per image and label, even for a frequently chosen partner.
    mass = eligible.float() / eligible.sum(1, keepdim=True).clamp_min(1)
    return risk, mass, wrong


def factor_risk(gate, signal, distance, truth, permission, beta, temperature):
    """Give a missed crossing gradients even when sigmoid(gate)*tanh(signal) is flat."""
    side = distance >= 0
    toward = (1 - 2*side.float())[:, None] * signal
    gap = distance.abs()[:, None]
    wrong = (side != truth.bool())[:, None]
    valid = permission & (gap < beta)
    # A symmetric feasible factor bound: beta * sqrt(r) * sqrt(r) = required shift.
    # Leave half the remaining headroom near beta so targets have finite logits.
    repair = gap + (.5*(beta-gap)).clamp(0, temperature)
    safe = (gap-temperature).clamp_min(0)
    required = torch.where(wrong, repair, safe)
    bound = (required/beta).clamp(0, 1).sqrt().clamp(1.e-5, 1-1.e-5)
    move = beta * gate.detach().sigmoid() * toward.detach().tanh()
    needs_credit = valid & torch.where(wrong, move < repair, move > safe)
    direction = torch.where(wrong, 1., -1.)
    a = (direction*(torch.logit(bound)-gate)).relu()
    b = (direction*(torch.atanh(bound)-toward)).relu()
    zero = torch.zeros_like(gate)
    loss = .5*(F.smooth_l1_loss(a,zero,reduction='none')+F.smooth_l1_loss(b,zero,reduction='none'))
    return torch.where(needs_credit, loss, zero)


def repair_loss(reader, s, st, t, menu, obs, y):
    part = reader.steps[t].proposal
    temp = reader.repair['tau_temperature']
    dist = margin(s, st).detach()
    use = menu['permission'] & menu['legal'][..., None]
    use = use & ((s['p0'] > 0) & (s['p0'] < 1))[:, None]

    def regret(d):
        return crossing_risk(d, dist, y, use, part.beta, temp)

    factual, w, wrong = regret(obs['proposal'])
    shadow, _ = part.state_only(menu)
    readfree = regret(shadow)[0]

    def balance(r):
        return .5 * (train.balanced(r, w * wrong) + train.balanced(r, w * ~wrong))

    # Score a matched displacement with the same forecast and question. Only
    # assign address credit to the focal label; the partner cannot hijack it.
    cells, sites, ok = displaced(reader.reader, menu, st)
    alt = reader.rebind(s, st, t, dict(menu, centers=cells, sites=sites))
    valid = menu['legal'] & alt['legal'] & ok
    with torch.no_grad():
        values = reader.reader.purchase(s, cells, menu['op'], valid, sites=sites)
        sham = reader.observe(s, st, t, menu, valid, values=values)
        moved = regret(sham['proposal'])[0]
        j = menu['question'][..., None]
        valid = valid & (w.gather(2, j).squeeze(2) > 0)
        a, b = [r.gather(2, j).squeeze(2) for r in (factual, moved)]
    rank, advantage = rank_locked(menu['address_logp'], alt['address_logp'], a, b, valid)
    direct, control = balance(factual), balance(readfree)
    loss = direct + control + reader.repair['advantage_weight'] * rank
    credit = reader.repair.get('factor_credit', 0.)
    factor = direct.new_zeros(())
    if credit:
        gate, signal, _ = part.factors(obs['e'], menu)
        factor = balance(factor_risk(gate, signal, dist, y, use, part.beta, temp))
        loss = loss + credit * factor
    return loss, dict(repair=direct, shadow=control, address=rank, factor=factor,
                      wins=((advantage > 0) & valid).sum(), pairs=((advantage != 0) & valid).sum(),
                      reachable=(w.bool() & wrong).any(1).sum())


def detached(state):
    return {k: v.detach() if torch.is_tensor(v) else v for k, v in state.items()}


def prefix(policy, s, st, menu, obs, ref, explore):
    # STOP and a one-read commitment are respected on-policy. Separate random
    # training prefixes may explore a second read, never bypassing grants.
    with torch.no_grad():
        chosen, buy, info = policy.select(s, st, 0, ref)
        random = torch.rand(len(buy), device=buy.device) < explore
        sample = torch.multinomial(menu['legal'].float(), 1)
        ids = torch.where(random[:, None], sample, chosen['index'])
        grant = take(policy.price(s, st, 0, menu, ref)['grant'], ids)
        active = buy | random
        onward = (buy & ~info['commit_one']) | random
    ins, read = choose(menu, ids), choose(obs, ids)
    ins['permission'] = ins['permission'] & grant
    read['active'] = active[:, None]
    with torch.no_grad():
        decision = policy.approve(s, st, 0, ins, read, ref)
        if (decision['approved'] & ~ins['permission']).any():
            raise AssertionError('Training prefix escalated permissions')
    # Keep history differentiable, but never optimize the target via the prior logit.
    after = policy.advance(st, ins, read, decision)
    return after, onward, dict(would_buy=buy.sum(), explored=random.sum(),
                              on_policy_second=(onward & ~random).sum(),
                              first_approved=decision['approved'].sum())


def online_loss(policy, s, y, ref, plan, rollout=True, nav_factor=1.):
    if not plan['active'] or not policy.navigation_ready.item():
        raise RuntimeError('Policy not armed')
    s = dict(s, p0=s['p0'].detach(), original=s['original'].detach())
    st = start(s)
    losses, stats = [], {}
    for t in (0, 1):
        menu = policy.menu(s, st, t)
        if t:
            menu['legal'] = menu['legal'] & onward[:, None]
        legal = menu['legal']
        obs = policy.observe(s, st, t, menu, legal)
        if not t:
            nxt, onward, summary = prefix(policy, s, st, menu, obs, ref, plan['explore'])
            stats.update(summary)
        dims = valid_channels(menu['op'], obs['sigma'].size(-1)) & legal[..., None]
        err = obs['values'].detach() - obs['mu']
        residual = (err[:, :, 0]-err[:, :, 1]).detach()
        sigma = obs['sigma']
        prediction = masked_mean(err.square().mean(2)+.5*(residual/sigma).square()+sigma.log(), dims)
        writer, write = repair_loss(policy, s, st, t, menu, obs, y)
        # Do not let the assessor train a writer to manufacture its own labels.
        # The route still learns through the question and spatial interaction.
        use = menu['permission'] & legal[..., None]
        approval, _, _ = train.approve_loss(policy, detached(s), detached(st), t,
                                            detached(menu), detached(obs), y, use, legal.any(1))
        route, meters, _ = train.immediate_loss(policy, s, st, t, ref, menu, obs, y)
        loss = writer + .1*prediction + .25*approval + .25*route
        if not t and rollout:
            nav, diag, _ = train.continuation_loss(policy, s, st, ref, menu, y)
            loss = loss + .25*plan['navigation']*nav*nav_factor
            stats.update(nav=nav.detach(), nav_paid=diag['paid'], feedback_changes=diag['feedback_changes'])
        losses.append(loss)
        for k, v in dict(**write, predict=prediction, approval=approval, route=route,
                         act_edits=meters['act_changed'], exp_edits=meters['exp_changed']).items():
            stats['read%d_%s' % (t+1,k)] = v.detach()
        if not t:
            st = nxt
    return .5*sum(losses), stats
