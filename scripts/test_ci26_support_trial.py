import torch

from ci26_support_trial import exact_spatial,fy15,measurements


def test_fy_hard_miss_and_unknown_are_distinct():
    z = torch.tensor([[[4.,0.,0.],[0.,4.,0.]]],requires_grad=True)
    p = exact_spatial(z)
    t = torch.tensor([[[0.,0.,1.],[0.,0.,1.]]])
    mask = torch.tensor([[1.,0.]])
    st = dict(predicate_map_target=t,predicate_map_mask=mask,predicate_target=mask,
              predicate_counter_mask=mask*0)
    x = measurements(z,p.detach(),st)
    assert x['full_miss'].tolist()==[1.,0.]
    assert x['old_attract'].sum()==0 and x['fy_attract'].sum()==1
    g, = torch.autograd.grad(fy15(z,p,t,mask),z)
    torch.testing.assert_close(g,torch.tensor([[[1.,0.,-1.],[0.,0.,0.]]]))


def test_fy_value_is_translation_invariant_and_matches_finite_differences():
    z = torch.tensor([[[.3,-.7,1.1,-2.],[.5,.4,.4,-.3]]],dtype=torch.double,requires_grad=True)
    t = torch.tensor([[[1.,1.,0.,1.],[1.,2.,1.,0.]]],dtype=z.dtype)
    def loss(x):
        return fy15(x,exact_spatial(x,n_iter=60),t,torch.ones_like(t[:,:,0]))
    assert loss(z)>0
    torch.testing.assert_close(loss(z),loss(z+4.))
    assert torch.autograd.gradcheck(loss,(z,))


def test_fy_is_zero_at_optimum_or_without_maps():
    z = torch.tensor([[[.2,.3,.4]]],requires_grad=True)
    p = exact_spatial(z)
    assert abs(fy15(z,p,p.detach(),torch.ones(1,1)).item())<1.e-6
    zero = fy15(z,p,p*0,torch.zeros(1,1))
    assert zero.item()==0 and torch.autograd.grad(zero,z)[0].abs().sum()==0
