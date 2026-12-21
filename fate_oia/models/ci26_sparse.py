"""Repair the threshold derivative without perturbing Replay's forward path."""
import torch

from .acpr_sparse_ops import entmax15_bisect


def implicit_vjp(p, upstream, dim=-1):
    # For sum(p)=1, differentiation gives a sqrt(p)-weighted centering term.
    dtype = torch.float64 if p.dtype == torch.float64 else torch.float32
    root = p.to(dtype).sqrt()
    g = upstream.to(dtype)
    center = (root*g).sum(dim, keepdim=True)/root.sum(dim, keepdim=True).clamp_min(1.e-12)
    return (root*(g-center)).to(p.dtype)


class _Threshold(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, dim, iterations):
        p = entmax15_bisect(x, dim=dim, n_iter=iterations)
        ctx.save_for_backward(p)
        ctx.dim = dim
        return p

    @staticmethod
    def backward(ctx, upstream):
        p, = ctx.saved_tensors
        return implicit_vjp(p, upstream, ctx.dim), None, None


def exact_spatial(x, dim=-1, n_iter=32):
    return _Threshold.apply(x, dim, n_iter)


def bind_spatial(model, distribution=exact_spatial):
    model.foundation.trunk.spatial_distribution = distribution
    model.foundation.predicate_head.spatial_distribution = distribution
