"""Directional predicate ranking. No new inputs or weights at inference."""
import torch
from torch.nn import functional as F
import ci33_witness as old
from ci29_parent import check

ARMS = ('original', 'd0', 'protected', 'sham', 'coupled')
PLAN = dict(parent=old.PLAN, arms=list(ARMS), first_active_epoch=2, reason_scale=1.,
            add_only=[2, 3], derivative='bounded positive increment, per endpoint',
            sham='cyclic within action, truth and view', train_only=True)


def weights(field, y, groups):
    a, r = y[:, :4], y[:, 4:]
    owner = F.one_hot(old.mapping('paired', y.device), 4).float()
    eligible = (a[:, None] > 0) & (a[None, :] == 0) & (groups[:, None] != groups[None, :])[:, :, None]
    u = field[:, :4].detach()
    full = eligible.float() * (-(u[:, None] - u[None, :]).abs()).exp()
    dist = (r[:, None] - r[None, :]).abs() @ owner
    return full * (-old.PLAN['hamming'] * dist).exp(), full, owner


def rotate(mass, a):
    # Rotate separately inside each of the two truth strata, never across views.
    b = len(a) // 2
    truth = a.view(2, b, 4).transpose(1, 2).long()
    order = truth.argsort(dim=-1, stable=True)
    pos = torch.arange(b, device=a.device).view(1, 1, b)
    n0 = b - truth.sum(-1, keepdim=True)
    start = torch.where(pos < n0, 0, n0)
    length = torch.where(pos < n0, n0, b - n0)
    src = start + (pos - start + 1) % length.clamp_min(1)
    x = mass.view(2, b, 4).transpose(1, 2)
    out = torch.zeros_like(x).scatter(2, order, x.gather(2, order.gather(2, src)))
    return out.transpose(1, 2).reshape_as(mass)


def pressure(z, y, w0, full, owner):
    def norm(w):
        return w / w.sum((0, 1)).clamp_min(1.e-6)
    inc = (norm(full) - norm(w0)).clamp_min(0.)
    a = y[:, :4]
    # Exact absolute derivative of the positive part of the pair-weight change.
    margin = old.PLAN['action_margin'] - (z[:, None] - z[None, :])
    slope = margin.sigmoid() / (1. + F.softplus(margin) / old.PLAN['smooth_cap']).square()
    edge = inc * slope * (old.PLAN['weight'][1] / 4.)
    mass = edge.sum(1) + edge.sum(0)
    role = (torch.arange(21, device=a.device) < 15).float()
    target = owner[None] * y[:, 4:, None] * (a[:, None] == role[None, :, None])
    target[:, :, :2] = 0.
    n = target.sum(1)
    return mass * (n > 0), target / n.clamp_min(1.)[:, None]


def extra(field, local, y, groups, arm):
    z = old.action_mix(local[:, :4])
    w0, full, owner = weights(field, y, groups)
    if arm == 'd0':
        margin = old.PLAN['action_margin']
        return old.PLAN['weight'][1] * (old.compare(z, full, margin) - old.compare(z, w0, margin)), None
    check(arm in ARMS[2:], 'Unknown intervention')
    mass, target = pressure(z.detach(), y, w0, full, owner)
    used = rotate(mass, y[:, :4]) if arm == 'sham' else mass
    # Tangent surrogate: its first derivative is exactly the selected pair pressure.
    delta = (1. - 2. * y[:, :4]) * (z - z.detach())
    loss = (2. * used * F.softplus(delta)).sum()
    if arm == 'coupled':
        credit = (target * mass[:, None]).sum(2)
        loss = loss + PLAN['reason_scale'] * (credit * F.softplus(-local[:, 4:])).sum()
    return loss, (mass, used, target)


def objective(p, h, raw, y, g, k, active, probe):
    if not active:
        base, _, counts = old.objective(p, h, raw, y, g, 'paired', False, False)
        info = dict(active=False, base=float(base.detach()), extra=0.) if probe else {}
        return base, info, counts
    if k == 'original':
        return old.objective(p, h, raw, y, g, 'paired', True, probe)
    captured = []
    def observe(_, args, out):
        captured.append((out[0] if isinstance(out, tuple) else out)['z'])
    hooks = [h[n].register_forward_hook(observe) for n in ('field', 'detail')]
    try:
        base, _, counts = old.objective(p, h, raw, y, g, 'paired', True, False)
    finally:
        for handle in hooks:
            handle.remove()
    check(len(captured) == 2, 'Missing field or detail')
    bonus, data = extra(*captured, y, g, k)
    info = {}
    if probe:
        anchor = h['detail'].kv.weight
        a = torch.autograd.grad(base, anchor, retain_graph=True)[0].flatten()
        b, dz = torch.autograd.grad(bonus, [anchor, captured[-1]], retain_graph=True)
        b = b.flatten()
        check(torch.isfinite(dz).all() and torch.isfinite(b).all(), 'Nonfinite auxiliary gradient')
        info = dict(base=float(base.detach()), extra=float(bonus.detach()), ratio=float(b.norm()/a.norm()),
                    cosine=float(F.cosine_similarity(a, b, 0)), action=float(dz[:, :4].norm()),
                    reason=float(dz[:, 4:].norm()), witness=float(torch.autograd.grad(
                        bonus, h['detail'].rq.weight, retain_graph=True)[0].norm()))
        if data is not None:
            mass, used, target = data
            for bit in (0, 1):
                mask = y[:, :4] == bit
                torch.testing.assert_close((mass*mask).sum(0), (used*mask).sum(0))
            check(not dz[:, :2].count_nonzero() and not (dz[:, 4:] * (1-y[:, 4:])).count_nonzero(), 'Credit leak')
            info.update(mass=mass.sum(0).tolist(), moved=float((mass-used).abs().sum()),
                        blank=float((used * (target.sum(1) == 0)).sum()))
    return base + bonus, info, counts
