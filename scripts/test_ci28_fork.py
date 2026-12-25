"""Exercise conditional recruitment, gradient ownership and joint path cuts on CPU."""
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

import ci28_fork as f
import ci28_demand as d
import ci28_exchange as ex
import ci28_fcrd as ref


class Context(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn=nn.Module()
        self.attn.qkv=nn.Linear(384,384)

    def forward(self,x):
        return x+self.attn.qkv(x.mean(1,keepdim=True))


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks=nn.ModuleList([nn.Identity() for _ in range(10)]+[Context()])
        self.norm=nn.LayerNorm(384)

    def prepare_tokens(self,x):
        return x


def main():
    torch.manual_seed(f.SEED)
    torch.set_num_threads(3)
    b=4
    backbone=Tiny().eval().requires_grad_(False)
    dino=SimpleNamespace(backbone=backbone)
    spec=dict(counts=[1.]*16,priors=[.25]*25)
    head,nets,optim=f.build(d,ex,ref,Path('ci28_exchange.py'),spec,backbone)
    batch={'image':torch.randn(b,3601,384)}
    y=torch.randint(2,(b,25)).float()
    y[0,:4],y[1,:4]=1.,0.
    y[:2,4:]=0.
    groups=torch.tensor([0,1,2,2])
    raw,h=f.encode(ref,dino,batch)
    prop=f.propose(d,head,raw)
    assert torch.equal(prop['z'],head(raw)['z'])
    plan=f.choose(prop)
    for idx in plan.values():
        assert idx.shape==(b,192) and (idx.sort(1).values.diff(dim=1)>0).all()
        q,r=idx//25,idx%25
        addr=(q//16*5+r//5)*80+(q%16*5+r%5)+1
        assert torch.equal(batch['image'][torch.arange(b)[:,None],addr],f.gather(raw,h,idx)[1])
    masks=f.hidden_slots(b,'cpu',999)
    assert torch.equal(masks,f.hidden_slots(b,'cpu',999))
    assert not masks.gather(1,f.choose(f.propose(d,head,raw,masks))['dispute']).any()
    donor=f.donors(prop,groups)
    assert (groups[donor]!=groups).all()
    own=f.gather(raw,h,plan['dispute'])
    other=f.gather(raw,h,plan['dispute'],donor)
    assert torch.equal(own[0],other[0]) and not torch.equal(own[1],other[1])
    print('PASS: exact row-major mapping, clean base, hard proposal mask, disjoint budget, cross-source swap')
    starts=[p.clone().detach() for p in nets.parameters()]
    for t in (1,390,391,779):
        diag,paths=f.step(head,nets,optim,dino,ref,ex,d,batch,y,groups,t,True)
        if t==1:
            assert not paths and all(torch.equal(a,p) for a,p in zip(starts,nets.parameters()))
        else:
            assert list(paths)==list(f.ARMS) and all((diag[k][-4:]>0).all() for k in f.ARMS)
            assert all((v[1]>0)==(t>390) for pair in paths.values() for v in pair)
    print('PASS: warmup, zero initial correction, task-only gradient in both blocks, base isolated')
    x=f.views(d,head,nets,raw,h,backbone.norm,groups,True)
    assert all(torch.isfinite(v).all() for v in x.values())
    assert not (x['low_idx'][:,:,None]==x['chosen'][:,None]).any()
    assert all(not torch.equal(x[k],x['dispute']) for k in ['base','uniform','uncertain','donor','at_uniform','at_low'])
    assert not torch.equal(x['no_both'],x['no_link']) and not torch.equal(x['no_both'],x['no_private'])
    assert all(v.grad is None for v in backbone.parameters())
    assert all(net.r.skip.weight.grad.norm()>0 and net.a.skip.weight.grad.norm()>0 and net.map.weight.grad.norm()>0
               for net in nets.values())
    print('PASS: private cut, reason token cut, explicit link cut, spatial alternatives, shallow paths')


if __name__=='__main__':
    main()
