import torch
from ci26_orth_score import residual,objective


def sample():
    m = torch.linspace(-4,4,60)[:,None].expand(-1,3).clone()
    m[:,1] = .2
    m[:,2] = 0.
    y = (torch.arange(180).reshape(60,3)%4==1).float()
    w = .25+torch.exp(-m.abs())
    w[:,2] = 0
    return y,m,m.sigmoid(),w


def test_shortcuts_cannot_earn_credit():
    y,m,p,w = sample()
    r = residual(y,m,p,w)
    assert r.abs().sum()>0 and (r[:,2]==0).all()
    for side in (m>=0,m<0):
        for x in (torch.ones_like(m),m,p):
            assert ((r*w*side*x).sum(0).abs()<2.e-5).all()
            assert (objective(x*side,r)*w).sum()>=-1.e-6
    assert (objective(r,r)*w).sum()<0


def test_constant_or_missing_targets_give_no_incentive():
    y,m,p,w = sample()
    y = (m>=0).float()
    assert residual(y,m,p,w).abs().max()<1.e-5
    assert not residual(y,m,p,w*0).count_nonzero()


def test_only_the_writer_receives_gradient_and_sham_is_pulled_to_zero():
    y,m,p,w = sample()
    m.requires_grad_(True)
    r = residual(y,m,p,w)
    d = torch.zeros_like(y,requires_grad=True)
    sham = torch.ones_like(y,requires_grad=True)
    objective(d,r,sham).sum().backward()
    assert m.grad is None and (sham.grad>0).all()
    torch.testing.assert_close(d.grad,-r)
