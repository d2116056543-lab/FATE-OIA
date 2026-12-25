"""CPU tests: paired training arms, credit projection and direction-specific role masks."""
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

import ci28_joint as j
import ci28_demand as d
import ci28_exchange as ex
import ci28_fcrd as ref


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = nn.Module()
        self.attn.qkv = nn.Linear(16,16)

    def forward(self,x):
        return x+.25*self.attn.qkv(x).tanh()


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList(Block() for _ in range(12))
        self.norm = nn.Linear(16,384)

    def prepare_tokens(self,x):
        return x


def main():
    torch.manual_seed(9345)
    torch.set_num_threads(2)
    y = torch.zeros(6,25)
    y[[0,1,4],2:4] = 1.
    y[1,[13,16]] = 1.
    y[2,[19,22]] = 1.
    y[4,[13,16,21,24]] = 1.
    y[5,[15,18]] = 1.
    g = torch.arange(len(y))
    pr = j.prior_mass(y)
    torch.testing.assert_close(pr,torch.tensor([[1.,1.,2.,2.]]*2)/6)
    z = torch.zeros_like(y,requires_grad=True)
    a,r,count = j.supervision(z,y,g,z.detach(),pr)
    assert count[:8].tolist()==[1,1,2,2]*2 and a>0 and r>0
    da = torch.autograd.grad(a,z,retain_graph=True)[0]
    assert (da[[0,1,4],2:4]<0).all() and (da[[2,3],2:4]>0).all() and da[5].abs().sum()==0
    a0,r0,_ = j.supervision(z,y,g*0,z.detach(),pr)
    assert a0==r0==0
    print('PASS: 4 disjoint ordered cells, true label polarity, same-action reason pairs, no same-source shortcuts')
    ga = torch.randn(2,3600,24)
    gr = torch.randn_like(ga)
    ga[0,0] = -gr[0,0]
    v,stat = j.project(ga,gr)
    assert ((v-gr)*gr).sum(-1).min()>-1.e-5 and stat[3]<=1.50001*stat[2]
    torch.testing.assert_close(j.project(ga,gr*0)[0],ga)
    torch.testing.assert_close(j.project(gr*.5,gr)[0],gr*1.5)
    print('PASS: token conflict, exact zero-reference and cooperative limits')
    base = Toy().eval().requires_grad_(False)
    dino = SimpleNamespace(backbone=base)
    spec = dict(counts=[1.]*16,priors=[.25]*25)
    heads,tails,opt = j.build(d,ex,ref,Path('ci28_exchange.py'),spec,base)
    small = SimpleNamespace(reducer=lambda x: x.transpose(1,2).reshape(len(y),144,1,1152).expand(-1,-1,25,-1))
    batch = {'image':torch.randn(len(y),145,16)}
    totals = torch.zeros(len(j.GUIDED),29,dtype=torch.long)
    for t in [1,390,779]:
        diag,paths = j.step(heads,tails,opt,dino,small,ex,d,batch,y,g,t,True,pr,totals)
        expected = torch.cat((count[:8],count[16:])).long()*[1,390,779].index(t)
        assert torch.equal(totals,expected.expand_as(totals))
        for k in j.GUIDED:
            if t>1:
                assert all(0<item[2]<float('inf') for item in paths[k+'_pressure'])
        eq = lambda l,r: all(torch.equal(p,q) for p,q in zip(l.parameters(),r.parameters()))
        assert not any(p.grad is not None for p in base.parameters())
        assert eq(heads['frozen'],heads['roles'])==(t==1)
        if t!=390:
            assert eq(tails['joint'],tails['guided'])==(t==1)
        assert eq(tails['guided'],tails['projected'])==(t==1)
        if t==390:
            # Adam can give identical first updates for different same-sign gradients.
            for name in ('joint','projected'):
                pairs = zip(tails[name].parameters(),tails['guided'].parameters())
                assert any(not torch.equal(p.grad,q.grad) for p,q in pairs)
            assert eq(heads['guided'],heads['projected'])
        if t>1:
            assert diag['projected'][4]>0 and len(paths['projected'])==2
            assert all(v>0 for v in j.drift(tails['joint'],base.blocks[7:11]))
    print('PASS: first-epoch identity, both task paths in four blocks, isolated head gradients, nonzero adaptation')


if __name__=='__main__':
    main()
