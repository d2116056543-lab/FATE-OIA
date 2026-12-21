"""A shared logit shift cannot identify which of two identical sites is preferable."""
import torch
from ci26_dmrf import loss


def test_shared_shift():
    for value in (0., 1.):
        y = torch.full((12,25),value)
        z = torch.zeros_like(y)
        shift = torch.zeros(1,27,requires_grad=True)
        d = shift.expand(12,-1)
        rank,_ = loss(dict(live=d,sham=d,donor=d),y,z,z)
        grad = torch.autograd.grad(rank.sum(),shift)[0]
        old = float(grad.sum())
        assert abs(old-(1-2*value)) < 1.e-5
        from ci26_null_rank import paired_loss
        control = torch.zeros_like(d,requires_grad=True)
        score = paired_loss(d+control,d+control,y,z,z)
        new,local = torch.autograd.grad(score.sum(),(shift,control))
        assert torch.equal(new,torch.zeros_like(new)) and local.count_nonzero()==0
        live = torch.zeros_like(d,requires_grad=True)
        ctrl = torch.zeros_like(d,requires_grad=True)
        a,b = torch.autograd.grad(paired_loss(live,ctrl,y,z,z).sum(),(live,ctrl))
        assert a.count_nonzero()==a.numel() and torch.equal(a,-b)
        assert (a*(1-2*value)>0).all()
        print('NULL paired target',value,'old common',old,'new common',float(new.sum()))


if __name__=='__main__':
    test_shared_shift()
