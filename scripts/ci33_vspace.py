"""Probe what remains outside V separately from directions still available to K."""
import torch
from torch.nn import functional as F


ARMS = {'value': (0, 128), 'key': (128, 256), 'beyond_kv': (256, 1152),
        'beyond_v': (128, 1152), 'matched': (256, 384)}
PLAN = dict(arms={k:list(v) for k,v in ARMS.items()}, primary='beyond_v', fit=11646, cal=1312, outer=3124,
            batch=30, mirror=.25, test=False, cache=False, rms=[.15,.35,.70], seed=340033,
            conditioning='partial Newton step with intercept and 25 original scores removed',
            selector='single scale by primary calibration BCE, equal action and support weights',
            gate=dict(action_tp=8, advantage=6, support_ap=.012, permutation_p=.05), bins=20)


def basis(kv):
    key, value = kv.detach().double().chunk(2)
    assert key.shape == value.shape == (128, 1152)
    q, r = torch.linalg.qr(torch.cat([value, key]).T, mode='complete')
    assert r.diagonal().abs().min() > 1.e-7
    errors = dict(value=float((value @ q[:,128:]).abs().max()), key=float((key @ q[:,256:]).abs().max()),
                  orthogonal=float((q.T @ q - torch.eye(len(q), device=q.device)).abs().max()))
    assert max(errors.values()) < 1.e-10
    return q, errors


def block(x, arm):
    a, b = ARMS[arm]
    return x.unflatten(-1, (-1, 1152))[..., a:b].flatten(-2)


def extract(raw, local, aux, q):
    # Pool first: a linear feature projection commutes with fixed attention weights.
    x = raw.flatten(1, 2); aa = aux['aa'][:,2:]; ar = aux['ar'][:,9:]
    assert (aa.gt(0).sum(-1)==96).all() and (ar.gt(0).sum(-1)==48).all()
    a = (aa @ x - x.mean(1,keepdim=True)).double() @ q
    h = (ar @ x).double() @ q
    p = local['z'][:,13:].double().sigmoid().reshape(-1,2,2,3)
    signed = p * p.new_tensor([1., -1.])[None,:,None,None]
    pooled = (h.unflatten(1, (2,2,3))*signed.unsqueeze(-1)).sum((1,3)) / p.sum((1,3)).clamp_min(1.e-8).unsqueeze(-1)
    def combine(v, flip):
        n, m = v.chunk(2)
        return .75*n + .25*m[:, flip]
    return combine(torch.cat([a, pooled], -1), [1,0]), combine(h[:,:6], [3,4,5,0,1,2])


def controls(scores):
    return torch.cat([torch.ones_like(scores[:,:1]), scores], 1)


class PartialFit:
    """Sufficient statistics only. Remove the old-score subspace before regularization."""
    def __init__(self):
        self.n = 0

    def add(self, x, scores, offset, truth):
        n,k,_ = x.shape
        assert scores.shape==(n,25) and truth.shape==offset.shape==(n,k)
        h = controls(scores)[:,None].expand(-1,k,-1)
        t = torch.cat([h, x], -1).transpose(0,1).contiguous()
        prob = offset.sigmoid().T.unsqueeze(-1)
        wt = prob*(1.-prob)
        e = truth.double().T.unsqueeze(-1)-prob
        gram = t.transpose(1,2) @ (wt*t)
        rhs = t.transpose(1,2) @ e
        if not self.n:
            self.gram = gram; self.rhs = rhs
        else:
            self.gram.add_(gram); self.rhs.add_(rhs)
        self.n += n

    def solve(self):
        cov = self.gram[:,:26,:26].clone()
        cov.diagonal(dim1=-1,dim2=-2).add_(1.e-8)
        cross = self.gram[:,:26,26:]
        proj = torch.linalg.solve(cov, cross)
        residual = self.gram[:,26:,26:] - cross.transpose(1,2) @ proj
        rhs = self.rhs[:,26:] - proj.transpose(1,2) @ self.rhs[:,:26]
        result = {}
        for arm in ARMS:
            sel = block(torch.arange(rhs.shape[1], device=rhs.device), arm)
            matrix = residual.index_select(1,sel).index_select(2,sel)
            r = rhs.index_select(1,sel); matrix = .5*(matrix+matrix.transpose(1,2))
            # Normalize by total feature energy, not nominal block size.
            scale = matrix.diagonal(dim1=-2, dim2=-1).sum(-1)/self.n
            assert scale.min()>0 and torch.isfinite(scale).all()
            weights = []
            for rms in PLAN['rms']:
                penalized = matrix.clone()
                penalized.diagonal(dim1=-1,dim2=-2).add_(scale[:,None]/rms**2)
                w = torch.cholesky_solve(r, torch.linalg.cholesky(penalized))
                assert (penalized @ w-r).norm() < 1.e-7*(1+r.norm())
                weights.append(torch.cat((-(proj.index_select(2,sel) @ w), w), 1))
            result[arm] = torch.cat(weights, 2)
        return result


def apply(x, scores, weights):
    h = controls(scores)[:,None].expand(-1,x.size(1),-1)
    result = []
    for arm in ARMS:
        t = torch.cat([h,block(x, arm)],-1)
        result.append(torch.einsum('bkd,kdr->brk',t,weights[arm]))
    return torch.stack(result,1)
