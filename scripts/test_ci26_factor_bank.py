import numpy as np
import torch
from ci26_factor_bank import (Factors,GROUPS,TARGET,conditional_donors,group_targets,
                              losses,marginal,rivals)


def test_subtypes_shuffled_within_action_and_presence():
    rng = np.random.default_rng(19)
    y = rng.integers(0,2,(480,25))
    src = np.arange(len(y))//2
    r,use = conditional_donors(y,src,810)
    assert np.count_nonzero(r!=y[:,4:])>1000
    for k,(lo,hi) in enumerate(GROUPS):
        original,other = y[:,4+lo:4+hi],r[:,lo:hi]
        np.testing.assert_array_equal(original.any(1),other.any(1))
        assert not (use[:,k] & ~original.any(1)).any()
        for code in range(16):
            mask = y[:,:4] @ (1<<np.arange(4)) == code
            np.testing.assert_array_equal(original[mask].sum(0),other[mask].sum(0))
    fixed,valid = conditional_donors(y,np.zeros(len(y)),810)
    assert not valid.any() and np.array_equal(fixed,y[:,4:])


def test_rival_and_marginal():
    bits = ((torch.arange(16)[:,None] >> torch.arange(4)) & 1).double()
    y = torch.nn.functional.pad(bits.float(),(0,21))
    pos,alt = rivals(y,torch.randn_like(y))
    for j,a in enumerate(TARGET):
        assert (bits[pos[:,j],a] != bits[alt[:,j],a]).all()
        assert (bits[pos[1:-1,j]].sum(1)==bits[alt[1:-1,j]].sum(1)).all()
    state = torch.randn(16,6,16)
    z = torch.randn(16,16,dtype=torch.double)
    order = torch.randperm(16)
    delta = marginal(state,z[:,order],bits[order])
    prob = (z[:,None]+.75*state.double().tanh()).softmax(-1)@bits
    base = z.softmax(-1)@bits
    expect = prob[:,torch.arange(6),list(TARGET)].logit()-base[:,list(TARGET)].logit()
    torch.testing.assert_close(delta,expect.float())
    assert not marginal(torch.zeros_like(state),z,bits).count_nonzero()


def test_no_halo_or_label_bypass_and_correct_gradient_boundaries():
    torch.manual_seed(108)
    bank = Factors(12,8)
    raw = torch.randn(4,3,3600,12,requires_grad=True)
    v,g,h,cells,sites = bank.spatial(raw)
    neighborhood = sites[...,None]+torch.tensor([0,-1,1,-80,80])
    assert ((neighborhood//80//5)*16+neighborhood%80//5==cells[...,None]).all()
    assert (cells[:,:,0]!=cells[:,:,1]).all()
    e = bank.read(v,g,sites)
    torch.testing.assert_close(bank.read(v,g,sites.flip(2)),-e)
    torch.testing.assert_close(bank.read(v,g,sites,torch.arange(4)[:,None].expand(-1,6)),e)
    with torch.no_grad():
        bank.combo.normal_()
        bank.reason.normal_()
    out = {k:bank.heads(f) for k,f in dict(live=e,sham=-e,donor=e.roll(1,0),pool=h).items()}
    before = out['live']['state'].clone()
    with torch.no_grad():
        bank.reason.zero_()
    torch.testing.assert_close(before,bank.heads(e)['state'])
    y = torch.randint(0,2,(4,25)).float()
    terms = losses(out,y,y,y,y[:,4:],group_targets(y).bool(),torch.ones(6))
    deriv = torch.autograd.grad(terms['action'],[bank.query,bank.proj,bank.combo,
        out['sham']['state'],out['donor']['state']],allow_unused=True,retain_graph=True)
    assert deriv[2].abs().sum()>0 and all(deriv[i] is None for i in (0,1,3,4))
    (terms['group']+terms['typed']+terms['local']).backward()
    assert raw.grad is None and bank.query.grad.norm()>0 and bank.mix.grad.norm()>0
