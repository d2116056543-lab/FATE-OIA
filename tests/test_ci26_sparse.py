import pytest
import torch

from fate_oia.models.acpr_sparse_ops import entmax15_bisect
from fate_oia.models.ci26_sparse import exact_spatial


@pytest.mark.parametrize('dim', [0, -1])
def test_implicit_derivative_matches_numerical_jacobian(dim):
    x = torch.tensor([[-3.1, -.1, .4, .7, .2, .65], [.8, .3, .23, -.16, -2., .4]],
                     dtype=torch.float64, requires_grad=True)
    x = x.T if dim == 0 else x
    assert torch.autograd.gradcheck(lambda z: exact_spatial(z,dim,60), (x,), atol=1.e-6, eps=1.e-5)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_forward_identical_and_no_gradient_at_unselected_extrema(dtype):
    x = torch.tensor([[-6.,-.4,.1,.8,1.,.7]], dtype=dtype, requires_grad=True)
    p = exact_spatial(x)
    old = entmax15_bisect(x)
    assert torch.equal(p, old) and p[0,0] == 0
    dy = torch.tensor([[.1,1.,.6,-.4,-.2,-1.]],dtype=dtype)
    new, = torch.autograd.grad(p, x, dy)
    previous, = torch.autograd.grad(old, x, dy)
    assert previous[0,0].abs() > 1.e-5 and new[0,0] == 0
    assert new.float().sum().abs() < .006


def test_collapsed_and_tied_support_have_finite_derivatives():
    x = torch.tensor([[.1]*9, [10.]+[-10.]*8], requires_grad=True)
    p = exact_spatial(x)
    p[:,0].sum().backward()
    assert torch.isfinite(x.grad).all() and (x.grad[1] == 0).all()
    assert torch.allclose(x.grad.sum(1),torch.zeros(2),atol=1.e-6)


def test_make_base_opt_in_does_not_modify_legacy_path(monkeypatch):
    from types import SimpleNamespace
    from fate_oia.engine import ci26_base
    def create(cfg,device):
        return SimpleNamespace(foundation=SimpleNamespace(dino=torch.nn.Identity(),
                               trunk=torch.nn.Identity(),predicate_head=torch.nn.Identity()))
    monkeypatch.setattr(ci26_base.replay,'build_model',create)
    variant = ci26_base.make_base({},dict(sdpa=False,implicit_spatial=True))
    legacy = ci26_base.make_base({},dict(sdpa=False))
    for k in ('trunk','predicate_head'):
        assert getattr(variant.foundation,k).spatial_distribution is exact_spatial
        assert not hasattr(getattr(legacy.foundation,k),'spatial_distribution')
