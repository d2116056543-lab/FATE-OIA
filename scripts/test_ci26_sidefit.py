import torch

from ci26_sidefit import conditional_rank, dc_modes


def test_rank_removes_all_class_and_side_intercepts():
    torch.manual_seed(23)
    y = torch.zeros(8,25)
    y[::2] = 1
    margin = torch.tensor([-.3,-.3,-.5,-.45,.5,.5,.7,.65])[:,None].expand_as(y)
    d = torch.randn_like(y).requires_grad_()
    idx = torch.arange(8)
    loss,n = conditional_rank(d,y,margin,idx)
    assert n.tolist()==[32,168]
    side_offset = torch.randn(2,25)[(margin[:,0]>=0).long()]
    other,_ = conditional_rank(d+side_offset,y,margin,idx)
    torch.testing.assert_close(loss,other)
    loss.backward()
    for g in d.grad.chunk(2,0):
        torch.testing.assert_close(g.sum(0),torch.zeros(25),atol=1.e-7,rtol=0)
    assert (d.grad[::2]<0).all() and (d.grad[1::2]>0).all()


def test_pairs_cannot_cross_source_side_or_caliper():
    d = torch.randn(4,25,requires_grad=True)
    m = torch.tensor([.1,.1,-.1,1.3])[:,None].expand_as(d)
    y = torch.zeros_like(d)
    y[0] = 1.
    loss,n = conditional_rank(d,y,m,torch.tensor([3,3,4,5]))
    loss.backward()
    assert loss.item()==0 and n.sum()==0 and d.grad.count_nonzero()==0


def test_dc_uses_only_the_declared_two_five_point_crosses():
    x = torch.randn(1,3,60,8)
    sites = torch.tensor([[[12,41]]])
    offsets = torch.tensor([0,-1,1,-6,6])
    a = dc_modes(x,sites,offsets)
    assert a.shape==(1,1,16)
    x[:,:,1] = 50
    torch.testing.assert_close(dc_modes(x,sites,offsets),a)
    u,v = a.chunk(2,-1)
    torch.testing.assert_close(dc_modes(x,sites.flip(-1),offsets),torch.cat((u,-v),-1))
    same = x[:,0:1].expand_as(x)
    assert dc_modes(same,sites,offsets).abs().sum()>0
    assert dc_modes(x*0,sites,offsets).count_nonzero()==0
