"""Competing action/reason claims on fixed Witness addresses, before pooling."""
import torch
from torch.nn import functional as F
import ci33_bpe as bpe
from ci33_witness import OWNER
from ci29_parent import check


GROUPS = ((0, 3), (3, 9), (9, 12), (12, 15), (15, 18), (18, 21))
SUPPORT = (0, 1, 2, 3)
CONTRAST = (1, 0, 4, 5)
# A fixed permutation of membership, not a permutation of prediction outputs.
# Entries 3:9 span three real groups, rather than leaving the entire Stop group intact.
SHUFFLE = (6, 9, 12, 0, 10, 13, 16, 19, 1, 4, 14, 18, 3, 11, 15, 5, 7, 20, 2, 8, 17)
PLAN = dict(primary='claim', controls=['role', 'perm', 'mass'], batch=30, seed=334138,
            topk=[96, 48], mirror=.25, cache=False, test=False, fit=11646, folds=5,
            min_overlap=.05, max_overlap=.95, min_spread=.02, min_residual=.5,
            clip=.5, mean_share=.25, max_rate=.0015, role=list(SHUFFLE),
            gate='Reject if >2 degenerate actions or >10 degenerate reasons, median conditional '
                 'variance below .50, or no AP and pair advantage over patch shams on both tasks.')


def masks(wrong, device):
    order = list(SHUFFLE) if wrong else list(range(21))
    family = torch.zeros(6, 21, dtype=torch.float64, device=device)
    for k, (start, stop) in enumerate(GROUPS):
        family[k, order[start:stop]] = 1.
    owner = torch.tensor([0, 1, 2, 3, 2, 3], device=device)[family.argmax(0)]
    return family, owner


def claims(aa, ar, ia, ir, wrong=False):
    # Form ratios only at positive addresses. There is no 0/0 branch on omitted cells.
    f, owner = masks(wrong, ar.device)
    agg = f @ ar
    avg = agg / f.sum(1)[None, :, None]
    pos = avg[:, SUPPORT].gather(2, ia)
    neg = avg[:, CONTRAST].gather(2, ia)
    wa, wr = aa.gather(2, ia), ar.gather(2, ir)
    act = torch.stack((pos, neg), -1) / (wa + pos + neg)[..., None]
    total = ar.sum(1, keepdim=True).expand_as(ar).gather(2, ir)
    sib = agg[:, f.argmax(0)].gather(2, ir) - wr
    match = aa[:, owner].gather(2, ir)
    reason = torch.stack((wr / total, sib / total, match / (wr + match)), -1)
    return act, reason


def measure(weight, score, g, shuffle=None):
    w = weight.double() / weight.double().sum(2, keepdim=True)
    v = score.double(); d = v - (w * v).sum(2, keepdim=True)
    mass = (w[..., None] * g).sum(2)
    # Keep the true weighted masses INTACT. Only the assignment in the covariance
    # term is randomized; a single realization need not have zero covariance.
    if shuffle is not None:
        g = g.gather(2, shuffle[..., None].expand_as(g))
    cov = ((w * d)[..., None] * g).sum(2)
    return torch.cat((mass, cov), -1)


def aggregate(aa, ar, ia, ir, u, s, gen):
    wa = aa.gather(2, ia); wr = ar.gather(2, ir)
    check((wa > 0).all() and (wr > 0).all(), 'Missing addresses')
    real = claims(aa, ar, ia, ir); fake = claims(aa, ar, ia, ir, True)
    result = dict(moments=torch.cat((bpe.patch_stats(u, wa), bpe.patch_stats(s, wr)), 1))
    for key, w, v, t, f in [('act', wa, u, real[0], fake[0]), ('exp', wr, s, real[1], fake[1])]:
        idx = torch.rand(w.shape, generator=gen, device=w.device).argsort(2)
        main = measure(w, v, t); sham = measure(w, v, t, idx)
        check(torch.equal(main[..., :t.shape[-1]], sham[..., :t.shape[-1]]), 'Sham changed mass')
        result[key] = torch.stack((main, measure(w, v, f), sham), 1)
    return result


@torch.no_grad()
def observe(p, raw, gen):
    import ci33_query_probe as query
    _, local, aux, _, _ = query.predict(p.mod, p.net, raw, 'live')
    m = p.net['detail']
    v = F.layer_norm(m.kv(raw.flatten(1, 2)).chunk(2, -1)[1], (128,))
    aa, ar = aux['aa'].double(), aux['ar'].double()
    check((aa.gt(0).sum(2) == 96).all() and (ar.gt(0).sum(2) == 48).all(), 'Budget drift')
    ia = aa.topk(96, -1).indices; ir = ar.topk(48, -1).indices
    b = torch.arange(len(v), device=v.device)[:, None, None]
    va = (v - v.mean(1, keepdim=True))[b, ia]; vr = v[b, ir]
    for name, x, w, ix in [('h', va, aa, ia), ('hr', vr, ar, ir)]:
        rec = (x.double() * w.gather(2, ix)[..., None]).sum(2)
        torch.testing.assert_close(rec, aux[name].double(), rtol=.002, atol=.003)
    u = bpe.action(m, va, aux['c']); s = (vr * m.rout[:, None]).sum(-1)
    out = aggregate(aa, ar, ia, ir, u, s, gen)
    out.update(views=local['z'], energy=local['energy'])
    return {k: torch.stack(x.chunk(2), 1).cpu().numpy() for k, x in out.items()}
