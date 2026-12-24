"""CI27: coarse semantic proposals, paid bipolar reads and deferred error verification."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from fate_oia.models.ci26_scene import coarse, grammar_tables, take


def transport(similarity, iters=6, eps=.16, strength=.5):
    # Both marginals are relaxed. Scores for absent slots need not sum to one.
    logk = (similarity.float() - 1.) / eps
    n, m = similarity.shape[-2:]
    power = strength / (strength + eps)
    v = logk.new_zeros(len(logk), 1, m)
    for _ in range(iters):
        u = power * (-math.log(n) - (logk + v).logsumexp(2, keepdim=True))
        v = power * (-math.log(m) - (logk + u).logsumexp(1, keepdim=True))
    return (logk + u + v).exp()


def observations(x):
    # [paid, pole, layer, point, channel]. All detail modes use the very same addresses.
    mean = x.mean(3)
    common = mean.mean(2)
    space = x[:, :, :, 0] - x[:, :, :, 1:].mean(3)
    depth = mean[:, :, 1:] - mean[:, :, :-1]
    dc = torch.cat((common, (common[:, 0]-common[:, 1])[:, None]), 1)
    ac = torch.cat((space.flatten(1, 2), depth.flatten(1, 2),
                    space[:, 0]-space[:, 1], depth[:, 0]-depth[:, 1]), 1)
    return dc, ac


def equal_task(x):
    return .5 * (x[..., :4].mean(-1) + x[..., 4:].mean(-1))


def utility(b, q, ref):
    """Expected single-flip delta; never sum these as a final multi-flip F1."""
    direction = 1. - 2. * b.float()
    def priced(f, d):
        target = torch.where(b, 2. - f, f)
        return (2. * q - target) / (d + direction).clamp_min(1.)
    macro = priced(ref['f'], ref['den'])
    overall = priced(ref['overall'], torch.cat((ref['total'][0].expand(4), ref['total'][1].expand(21))))
    count = q.new_tensor([4] * 4 + [21] * 21)
    return ref['n'] * (.8 * macro / count + .2 * overall)


def authorize(b, q, ref, active, shared=False):
    gain = utility(b, q, ref)
    change = (gain > 0.) & active[:, None]
    if shared:
        # Coupled comparator: both tasks must propose a beneficial edit.
        both = change[:, :4].any(1) & change[:, 4:].any(1)
        change = change & both[:, None]
    return b ^ change


def seqlin(din, hidden, dout):
    return nn.Sequential(nn.Linear(din, hidden), nn.GELU(), nn.Linear(hidden, dout))


class Evidence(nn.Module):
    def __init__(self, names, grammar, width=64):
        super().__init__()
        _, priors = grammar_tables(names, grammar)
        self.register_buffer('positive', priors[4:, 0])
        self.register_buffer('negative', priors[4:, 1])
        idx = torch.arange(144)
        self.register_buffer('xy', torch.stack((idx % 16 / 15, idx // 16 / 8), -1))
        self.register_buffer('center', (idx // 16 * 5 + 2) * 80 + idx % 16 * 5 + 2)
        self.register_buffer('cross', torch.tensor([0, -1, 1, -80, 80]))
        self.width = width
        self.summary = nn.Sequential(nn.LayerNorm(384*6), nn.Linear(384*6, width), nn.LayerNorm(width))
        self.prototype = nn.Parameter(torch.randn(29, width) * .1)
        self.named = nn.Linear(width, 1)
        self.meta = seqlin(width*3 + 5, width, width)
        self.risk = seqlin(75, 128, 25)
        self.context = seqlin(75, 96, width)
        self.proj = nn.Linear(384, 32, bias=False)
        self.semantic = seqlin(3*32, 96, width)
        self.contrast = seqlin(15*32, 96, width)
        self.details = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU())
        self.combine = nn.Linear(width, 32, bias=False)
        self.interaction = seqlin(32+3, 64, width)
        self.action = seqlin(width*2, 80, 4)
        self.reason = seqlin(width*2, 96, 21)
        self.first = seqlin(width*2, 96, 1)
        self.pre = seqlin(width*3, 96, 1)
        self.after = seqlin(width*4, 96, 1)

    def propose(self, raw, p, tau, attention, predicates, confidence, mode='uot'):
        # Only public frozen fields and predictions of the correct excluded-source head.
        raw, p, tau = raw.detach(), p.detach(), tau.detach()
        if raw.shape[1:] != (3, 3600, 384) or p.shape != (len(raw), 25):
            raise ValueError('Unexpected DINO or label layout')
        blocks = raw.reshape(len(raw), 3, 9, 5, 16, 5, 384)
        summary = torch.cat((blocks.mean((3, 5)), blocks.amax((3, 5))), 1)
        cells = self.summary(summary.flatten(2, 3).transpose(1, 2).flatten(2).float())
        sim = F.normalize(self.prototype, dim=1) @ F.normalize(cells, dim=2).transpose(1, 2)
        pred = coarse(predicates.detach().float()) * confidence.detach().float()[..., None] * 3600
        pos = self.positive @ pred / self.positive.sum(1).clamp_min(1)[:, None]
        neg = self.negative @ pred / self.negative.sum(1).clamp_min(1)[:, None]
        cue = coarse(attention.detach().float())[:, 4:] * 3600
        semantic = .22 * (pos.log1p() - .5 * neg.log1p()) + .12 * cue.log1p()
        if mode == 'shuffle':
            semantic = semantic.roll(1, 1)
        sim = sim + F.pad(semantic, (0, 0, 0, 8))
        mass = sim.div(.16).softmax(2) / 29 if mode == 'attention' else transport(sim)
        named_score, named_id = mass[:, :21].max(1)
        open_score, open_id = mass[:, 21:].max(1)
        n = 16 if mode == 'named' else 12
        primary = named_score.topk(n, 1).indices
        alternative = open_score.scatter(1, primary, -1.).topk(16 - n, 1).indices
        cells_id = torch.cat((primary, alternative), 1)
        identity = torch.cat((named_id.gather(1, primary), 21+open_id.gather(1, alternative)), 1)
        weights = take(mass, identity)
        weight = weights.gather(2, cells_id[..., None]).squeeze(2)
        # Nearby low-response reference, not another expensive visual search.
        distance = (self.xy[cells_id][:, :, None] - self.xy).square().sum(-1)
        reference = (weights / weights.amax(-1, keepdim=True).clamp_min(1e-8) + .7*distance
                     ).masked_fill(distance < .025, torch.inf).argmin(-1)
        poles = torch.stack((cells_id, reference), -1)
        meta = self.meta(torch.cat((take(cells, cells_id), take(cells, reference), self.prototype[identity],
                                   self.xy[poles].flatten(2), (weight*144*29).log1p()[..., None]), -1))
        b = p >= tau
        pf = p.float().clamp(1e-5, 1-1e-5)
        margin = torch.logit(pf) - torch.logit(tau.float().clamp(1e-5, 1-1e-5))
        prior = torch.where(b, -torch.logit(pf), torch.logit(pf))
        state = torch.cat((pf, margin, b.float()), 1)
        z0 = prior + self.risk(state)
        features = self.context(state)
        ctx = features[:, None].expand_as(meta)
        first = self.first(torch.cat((ctx, meta), -1)).squeeze(-1)
        pool = (mass[:, :21] @ cells) / mass[:, :21].sum(-1, keepdim=True).clamp_min(1e-8)
        return dict(p=p, b=b, margin=margin, z0=z0, meta=meta, poles=poles, identity=identity,
                    state=features, first=first, mass=mass, named=self.named(pool).squeeze(-1),
                    saliency=weight, raw=raw)

    def acquire(self, s, idx, active, shift=0, donor=None):
        # Gather only purchased rows. A STOP never silently buys the first address.
        rows = active.nonzero(as_tuple=True)[0]
        which = take(s['poles'], idx)
        pole = (which[rows]+shift) % 144
        sites = self.center[pole][..., None]+self.cross
        donor_rows = rows if donor is None else donor[rows]
        field = s['raw'][donor_rows[:, None, None, None], torch.arange(3, device=rows.device)[None, None, :, None],
                         sites[:, :, None, :]].float()
        dc, ac = observations(self.proj(field))
        a, b = self.semantic(dc.flatten(1)), self.contrast(ac.flatten(1))
        out = a.new_zeros(len(idx), 2, self.width)
        out[rows] = torch.stack((a, b), 1)
        return out, torch.where(active[:, None], which, -1)

    def content(self, obs, mode='both'):
        if mode == 'both':
            return obs.sum(1)
        if mode == 'common':
            return obs[:, 0]
        if mode == 'contrast':
            return obs[:, 1]
        raise ValueError(mode)

    def second(self, s, a, x):
        meta = s['meta']
        fixed = torch.cat((s['state'][:, None].expand_as(meta), take(meta, a)[:, None].expand_as(meta), meta), -1)
        pre = self.pre(fixed).squeeze(-1)
        live = pre.detach() + self.after(torch.cat((fixed, x[:, None].expand_as(meta)), -1)).squeeze(-1)
        # Do not allow the second target to be either pole already queried.
        used = take(s['poles'], a)
        illegal = (s['poles'][:, :, 0, None] == used[:, None]).any(-1)
        return pre.masked_fill(illegal, -torch.inf), live.masked_fill(illegal, -torch.inf)

    def audit_logits(self, s, a, b, xa, xb):
        ma, mb = take(s['meta'], a), take(s['meta'], b)
        ha = self.details(xa + ma) - self.details(ma)
        hb = self.details(xb + mb) - self.details(mb)
        ca, cb = take(s['poles'], a), take(s['poles'], b)
        delta = self.xy[ca[:, 0]]-self.xy[cb[:, 0]]
        overlap = (ca[:, :, None] == cb[:, None]).any(2).float().mean(1, keepdim=True)
        pair = torch.cat((self.combine(ha)*self.combine(hb), delta, overlap), 1)
        ix = self.interaction(pair) - self.interaction(F.pad(pair[:, -3:], (32, 0)))
        all_h = torch.stack((torch.zeros_like(ha), ha, hb, ha+hb+ix), 1)
        inp = torch.cat((all_h, s['state'][:, None].expand_as(all_h)), -1)
        dz = torch.cat((self.action(inp), self.reason(inp)), -1)
        # Bounded on error log-odds, not on the gap to the old decision boundary.
        return s['z0'].detach()[:, None] + 8. * torch.tanh((dz - dz[:, :1])/8.)

    def route(self, s, ref, budget=None, mode='live', content='both', cost=.0025,
              fixed=None, donor=None, shared=False):
        score = s['first']
        if mode == 'random':
            score = torch.rand_like(score)
        if mode == 'saliency':
            score = s['saliency']
        a = score.argmax(1) if fixed is None else fixed['a']
        if budget is not None:
            budget = torch.as_tensor(budget, device=score.device).expand(len(score))
            if ((budget < 0) | (budget > 2) | (budget != budget.long())).any():
                raise ValueError('Invalid read count')
        read_a = score.amax(1)>cost if budget is None else budget>=1
        swap = mode == 'wrong_content'
        xa, ca = self.acquire(s, a, read_a, shift=71 if swap else 0, donor=donor if mode=='donor' else None)
        ha = self.content(xa, content)
        feedback = ha
        if mode == 'wrong_feedback':
            if donor is None:
                raise ValueError('Need source-disjoint feedback donors')
            feedback = ha[donor]
        pre, live = self.second(s, a, feedback)
        second = pre if mode == 'pre' else live
        if mode in ('saliency','random'):
            second = score.masked_fill(~torch.isfinite(pre), -torch.inf)
        b = second.argmax(1) if fixed is None else fixed['b']
        read_b = read_a & ((second.amax(1)>cost) if budget is None else budget>=2)
        xb, cb = self.acquire(s, b, read_b, shift=71 if swap else 0, donor=donor if mode=='donor' else None)
        hb = self.content(xb, content)
        z = self.audit_logits(s, a, b, ha, hb)
        count = read_a.long()+read_b.long()
        selected = torch.where(read_b, 3, count)
        q = take(z, selected).sigmoid()
        if mode == 'state':
            q = s['z0'].sigmoid()
        decision = authorize(s['b'], q, ref, read_a, shared)
        return dict(a=a, b=b, first=ca, second=cb, count=count, q=q, z=z,
                    decision=decision, pre=pre.argmax(1), live=live.argmax(1),
                    first_value=score.amax(1), second_value=second.amax(1),
                    label_a=take(s['identity'], a), label_b=take(s['identity'], b))
