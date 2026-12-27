"""Isolate the utility of an instance-conditioned query in one predicate witness head."""
import copy
import torch
from torch import nn
from torch.nn import functional as F

import ci33_witness as old
import ci33_dual as dual
from ci29_parent import check

ARMS = ('original', 'anchor', 'literal', 'other_action', 'increment')
PLAN = dict(old.PLAN, ema=.05, max_gate=.5, utility=.25, relative=.05,
            donor='other prefix, same orientation, top quarter by paired distance',
            select='epoch four, train-side only', reference='same-head signed action BCE',
            anchor='half original dynamic and half static local objective',
            regret='square positive regret, detached denominator regret + relative * reference')
SWAP = [1, 0, 3, 2]
PI = [0, 1, 3, 2]


def build(ref):
    models = nn.ModuleDict({arm:copy.deepcopy(ref) for arm in ARMS})
    for arm in ARMS[1:]:
        m = models[arm]['detail']
        m.alpha = nn.Parameter(m.aq.new_zeros((1, 4, 1)))
        for key in ('mean_c', 'mean_u'):
            m.register_buffer(key, m.aq.new_zeros((1, 4, 128)))
        m.register_buffer('batches', torch.zeros((), device=m.aq.device, dtype=torch.long))
    return models


def norm(x):
    return F.layer_norm(x, (x.size(-1),))


def queries(m, c, update):
    if not hasattr(m, 'alpha'):
        return norm(m.aq+m.cond(c)), norm(m.aq+m.cond(torch.zeros_like(c))), norm(m.aq+m.cond(c[:, SWAP]))
    if update:
        check(m.training, 'Cannot update inference anchors')
        with torch.no_grad():
            rate = torch.where(m.batches == 0, 1., PLAN['ema'])
            m.mean_c.lerp_(c.detach().mean(0, keepdim=True), rate)
    u = m.cond(c-m.mean_c).tanh()
    center = u.mean(0, keepdim=True) if update else m.mean_u
    if update:
        with torch.no_grad():
            m.mean_u.lerp_(center.detach(), rate); m.batches.add_(1)
    anchor = norm(m.aq).unsqueeze(0).expand_as(c)
    gain = PLAN['max_gate']*m.alpha.sigmoid()
    live = norm(anchor+gain*(u-center))
    with torch.no_grad():
        other = norm(anchor+gain*(m.cond(c[:, SWAP]-m.mean_c).tanh()-center))
    return live, anchor, other


@torch.no_grad()
def donor(c, groups, step, train):
    # Use the same donor image for an action and its reflected counterpart.
    n = len(c)//2
    check(len(c) == 2*n and groups.shape == (n,), 'Expected one group per original')
    v = torch.cat((c[:n], c[n:, PI]), -1).transpose(0, 1)
    dist = torch.cdist(v, v, compute_mode='donot_use_mm_for_euclid_dist')
    valid = groups[:, None] != groups[None, :]
    count = valid.sum(1)
    gen = torch.Generator(device=c.device).manual_seed(626131+int(step))
    if train:
        order = dist.masked_fill(~valid, -1.).argsort(-1, descending=True)
        width = (count+3)//4
        rank = (torch.rand((4, n), generator=gen, device=c.device)*width).long()
        j = order.gather(-1, rank[..., None]).squeeze(-1)
    else:
        # A random valid source avoids selecting deliberately extreme evaluation negatives.
        j = torch.rand((4, n, n), generator=gen, device=c.device).masked_fill(~valid, -1.).argmax(-1)
    j = torch.where(count[None] > 0, j, torch.arange(n, device=c.device)[None]).T
    index = torch.cat((j, j[:, PI]+n), 0)
    candidate = c.gather(0, index[..., None].expand_as(c))
    weight = (c-candidate).norm(dim=-1)/(c.norm(dim=-1)+candidate.norm(dim=-1)+1.e-6)
    return index, weight, count > 0


def extract(mod, head, raw, update):
    f, m = head['field'], head['detail']
    field = f(raw); z = dual.bridge(field['z'], PLAN['bridge'])
    k, v = m.kv(raw.flatten(1, 2)).chunk(2, -1)
    k = norm(k+m.pos(f.geo)); v = norm(v)
    hr, ar = old.read(norm(m.rq(z.tanh()).reshape(len(z), 21, -1)), k, v, 48)
    r = z[:, 4:]+(hr*m.rout).sum(-1)
    owner = old.mapping('paired', z.device)
    roles = torch.cat((m.role[0](hr[:, :15]), m.role[1](hr[:, 15:])), 1)
    c = F.one_hot(owner, 4).float().T@(roles*r.detach().sigmoid().unsqueeze(-1))
    live, static, swap = queries(m, c, update)
    return dict(field=field, energy=dual.bridge(field['energy'], PLAN['bridge']),
                k=k, v=v-v.mean(1, keepdim=True), hr=hr, ar=ar, r=r, c=c,
                live=live, static=static, swap=swap)


def read(mod, head, s, query):
    m, f = head['detail'], head['field']; c = s['c']
    h, aa = old.read(query, s['k'], s['v'], 96)
    direct = m.path[0](h)
    def delta(v):
        return (F.gelu(norm(v))*m.aout).sum(-1)
    change = delta(direct+m.path[1](c)+m.path[2](h*m.path[3](c).tanh()))
    energy = s['energy']+change@f.states.T
    local = dict(z=torch.cat((mod.addon.marginal(energy, f.states), s['r']), 1), energy=energy)
    both = dual.joint(head, local['z'], None)
    z = torch.cat((old.action_mix(local['z'][:, :4]), both[:, 4:]), 1)
    aux = dict(h=h, aa=aa, c=c, disc=delta(direct))
    return local, aux, z, both


def cross_query(m, s, groups, step, train):
    center = m.mean_c if hasattr(m, 'mean_c') else 0.
    index, w, ok = donor(s['c'].detach()-center, groups, step, train)
    q = s['live'].detach().gather(0, index[..., None].expand_as(s['live']))
    return q, w, ok, index


def local_loss(mod, head, field, y, groups, branch):
    local, aux, z, _ = branch
    task = dual.task(mod, local, y, head['field'].prior, field['z'].detach())
    final = 4.*dual.balanced(F.binary_cross_entropy_with_logits(z, y, reduction='none'))+.2*dual.ranking(z, y, groups)
    terms, counts = old.pair_terms(y, groups, field, local, z, aux, 'paired')
    loss = task+.5*final+sum(w*t for w, t in zip(PLAN['weight'][1:], terms))
    return loss, counts


def restricted(value, m):
    # Exact first-order gradient projection. Even the anchor and the input to the
    # query MLP are excluded; using a detached K alone would not enforce this.
    params = [m.alpha, *m.cond.parameters()]
    grad = torch.autograd.grad(value, params, retain_graph=True, create_graph=False)
    return value.detach()+sum(((p-p.detach())*g.detach()).sum() for p, g in zip(params, grad))


def objective(p, head, raw, y, groups, arm, step, probe):
    if arm == 'original':
        return old.objective(p, head, raw, y, groups, 'paired', True, probe)
    m = head['detail']; f = head['field']; n = len(raw)//2
    s = extract(p.mod, head, raw, True)
    dynamic = read(p.mod, head, s, s['live']); static = read(p.mod, head, s, s['static'])
    dl, counts = local_loss(p.mod, head, s['field'], y, groups, dynamic)
    sl, _ = local_loss(p.mod, head, s['field'], y, groups, static)
    loss = dual.task(p.mod, s['field'], y, f.prior)+.5*(dl+sl)
    q, weight, valid, _ = cross_query(m, s, groups[:n], step, True)
    def bce(branch):
        return F.binary_cross_entropy_with_logits(branch[3][:, :4], y[:, :4], reduction='none')
    with torch.no_grad():
        wrong = read(p.mod, head, s, s['swap'] if arm == 'other_action' else q)
        reference = torch.minimum(bce(static), bce(wrong))
    adverse = F.relu(bce(dynamic)-(1.-PLAN['relative'])*reference)
    # Linear hinge can return the same gradient for all active counterfactuals.
    # A bounded slope of 2d/(d+rho*ref) retains information about their quality.
    regret = adverse if arm == 'literal' else adverse.square()/(adverse.detach()+PLAN['relative']*reference+1.e-6)
    utility = (weight*regret).sum()/weight.sum().clamp_min(1.e-6)
    projected = restricted(utility, m)
    if arm != 'anchor':
        loss = loss+PLAN['utility']*projected
    info = {}
    if probe:
        params = dict(head.named_parameters())
        grads = torch.autograd.grad(projected, list(params.values()), retain_graph=True, allow_unused=True)
        touched = {k:float(t.norm()) for k, t in zip(params, grads) if t is not None}
        targets = {k for k in params if k.startswith('detail.cond.') or k == 'detail.alpha'}
        check(set(touched) == targets and all(0 < u < float('inf') for u in touched.values()), 'Gradient isolation')
        check(valid.all() and (weight >= 0).all() and (weight <= 1.00001).all(), 'Invalid donors')
        check(torch.equal(dynamic[0]['z'][:, 4:], static[0]['z'][:, 4:]), 'Reason contamination')
        info = dict(projected=touched, utility=float(utility.detach()), valid=int(valid.sum()),
                    cf_better=float((bce(wrong) < bce(static).detach()).float().mean()),
                    applied=arm != 'anchor', weight=float(weight.mean()), active=float((adverse > 0).float().mean()))
    return loss, info, counts.detach()
