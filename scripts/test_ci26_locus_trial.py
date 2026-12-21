import torch

from ci26_locus_trial import contrasts, matched, two_reads


def test_poles_have_matched_injective_controls():
    cell = torch.arange(144)[:,None]
    centers = torch.stack((cell,(cell+1)%144),-1).expand(-1,25,-1)
    ids = torch.arange(144)
    middle = (ids//16*5+2)*80+ids%16*5+2
    sites = middle[centers]+torch.tensor([79,-81])
    ctrl,alt = matched(centers,sites,middle,torch.arange(144))
    assert not (ctrl[...,None]==centers[...,None,:]).any()
    assert not (ctrl[...,0]==ctrl[...,1]).any()
    assert (ctrl//16==centers//16).all()
    assert ((ctrl%16)*3//16==(centers%16)*3//16).all()
    assert torch.equal(alt-middle[ctrl],sites-middle[centers])
    p = torch.randperm(144)
    assert torch.equal(matched(centers[p],sites[p],middle,torch.arange(144)[p])[0],ctrl[p])


def test_antisymmetric_contrast_is_invariant_to_a_shared_scene():
    x = torch.randn(3,25,2,3,384)
    common = torch.randn(3,1,1,3,384)
    d = contrasts(x)
    torch.testing.assert_close(contrasts(x+common),d,atol=2.e-6,rtol=1.e-5)
    torch.testing.assert_close(contrasts(x.flip(2)),-d)
    assert contrasts(common.expand_as(x)).count_nonzero()==0


def test_fixed_two_read_budget_depends_on_pre_read_margin_only():
    m = torch.randn(31,25)
    m[0] = 4
    mask = two_reads(m)
    assert not mask[0].any()
    assert (mask[:,:4].sum(1)<=1).all() and (mask[:,4:].sum(1)<=1).all()
    for sl in (slice(0,4),slice(4,25)):
        a = m[:,sl].abs()
        assert torch.equal(mask[:,sl].any(-1),a.amin(1)<=1.5)
        assert (mask[:,sl] <= (a==a.amin(1,keepdim=True))).all()
