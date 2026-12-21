import torch

from ci26_diverse_sites import complement,measure,move_sites


def test_coarse_anchors_are_fixed_but_neighbors_are_not():
    score = -torch.arange(144).float().view(1,1,1,-1).expand(2,3,2,144).clone()
    keys = torch.zeros(2,144,8)
    keys[:,:14,0] = 1.
    top = complement(score,keys,0.)
    diverse = complement(score,keys)
    assert torch.equal(top[...,0],diverse[...,0])
    assert (top!=diverse).any()
    assert (diverse.flatten(2).sort(-1).values.diff(dim=-1)>0).all()
    assert torch.equal(top[0,0,0],torch.arange(0,10,2))
    assert torch.equal(top[0,0,1],torch.arange(1,10,2))


def test_placebo_is_bijective_and_preserves_row_and_third():
    ids = torch.arange(3600)
    moved = move_sites(ids)
    assert torch.equal(moved.sort().values,ids)
    assert (moved!=ids).all()
    assert torch.equal(moved//80,ids//80)
    assert torch.equal(moved%5,ids%5)
    assert torch.equal((moved%80//5)*3//16,(ids%80//5)*3//16)


def test_only_requested_values_are_visible():
    sites = torch.arange(10).reshape(1,1,2,5).expand(2,25,2,5)
    field = torch.ones(2,3,20,8)
    x,d = measure(field,sites)
    assert x.shape==(2,25,48)
    torch.testing.assert_close(d,torch.ones_like(d))
    field[:,:,10:] = float('nan')
    torch.testing.assert_close(measure(field,sites)[0],x)
    field[1,2,7,3] = -20.
    y,_ = measure(field,sites)
    assert torch.equal(x[0],y[0]) and not torch.equal(x[1],y[1])
