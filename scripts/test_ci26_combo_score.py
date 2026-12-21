import torch
from ci26_combo_score import edit,ContrastHead,twin_loss,donors


def test_marginal_equivalence_and_shift_invariance():
    bits = (torch.arange(16)[:,None]>>torch.arange(4))%2
    z = torch.linspace(-2.,1.,32,dtype=torch.double).reshape(2,16)
    v = torch.randn(2,4,16,dtype=torch.double)
    p = (z[:,None]+v).softmax(-1)@bits.double()
    q = z.softmax(-1)@bits.double()
    d = edit(z,bits,v)
    torch.testing.assert_close(d,p.diagonal(dim1=1,dim2=2).logit()-q.logit())
    torch.testing.assert_close(d,edit(z,bits,v+5))
    torch.testing.assert_close(edit(z,bits,torch.zeros_like(v)),torch.zeros_like(q))
    delta = torch.tensor([.2,-.3,.1,-.4],dtype=torch.double)
    tilt = (delta[:,None]*bits.T).expand_as(v)
    torch.testing.assert_close(edit(z,bits,tilt),delta.expand_as(q))


def test_locked_bit_and_per_question_gradient():
    x = torch.randn(3,4,6,requires_grad=True)
    z = torch.randn(3,6,requires_grad=True)
    bits = (torch.arange(6)[:,None]>>torch.arange(4))%2
    d = edit(z,bits,x)
    assert not d[:,3].count_nonzero()
    d[:,0].sum().backward()
    assert z.grad is None and torch.isfinite(x.grad).all() and x.grad[:,0].count_nonzero()
    assert not x.grad[:,1:].count_nonzero()


def test_identical_twin_no_direction_reward():
    bits = (torch.arange(8)[:,None]>>torch.arange(4))%2
    head = ContrastHead(7,8)
    x = torch.randn(5,25,7,requires_grad=True)
    z = torch.randn(5,8)
    d = head(x,z,bits)
    loss = twin_loss(d,d,torch.zeros_like(d),d)
    torch.testing.assert_close(loss,torch.full_like(loss,.69314718))
    loss.sum().backward()
    assert not head.a.grad.count_nonzero() and not head.r.grad.count_nonzero()


def test_matching_never_borrows_from_wrong_side_or_source():
    m = torch.tensor([[.1,-.1],[.15,.1],[.2,-.2],[-.15,-.55]])
    source = torch.tensor([1,1,2,3])
    edges = torch.ones(1,2)*.3
    idx,valid = donors(m,source,edges)
    assert idx[0,0]==2 and idx[0,1]==2
    assert not valid[1,1] and not valid[3].any()
    assert ((source[idx]!=source[:,None])|~valid).all()
