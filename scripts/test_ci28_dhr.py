"""CPU falsification checks; not an accuracy or generalization measurement."""
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import functional as F

import ci28_dhr as a
import ci28_fork as f
import ci28_demand as d
import ci28_exchange as ex
import ci28_fcrd as ref
from test_ci28_fork import Tiny


def same(left,right):
    return all(torch.equal(v,right.state_dict()[k]) for k,v in left.state_dict().items())


def test():
    torch.set_num_threads(3)
    torch.manual_seed(a.SEED)
    x = torch.randn(3,8,96)
    u,r = torch.randn_like(x),torch.randn_like(x)
    z = torch.zeros_like(x)
    for p,q in ((u,r),(u,u),(z,z),(z,r),(u,u*1.00001)):
        res = a.remove_basis(x,p,q)
        assert torch.isfinite(res).all()
        assert max((res*v).sum(-1).abs().max() for v in (p,q))<1.e-4
    assert torch.equal(a.remove_basis(u,z,z),u)
    assert a.remove_basis(u,u,z).abs().max()<2.e-6
    w,g = torch.ones(3,8,3600)/3600.,torch.ones(3,8,3)/3.
    assert torch.allclose(a.overlap(w,g),torch.ones(3,4),atol=2.e-6)
    g[:,:4],g[:,4:] = torch.tensor([1.,0.,0.]),torch.tensor([0.,0.,1.])
    assert a.overlap(w,g).max()==0
    print('PASS: orthogonality, collinear and null inputs; equal uniform and disjoint layer overlaps')
    backbone = Tiny().eval().requires_grad_(False)
    dino = SimpleNamespace(backbone=backbone)
    spec = dict(counts=[1.]*16,priors=[.25]*25)
    args = d,ex,ref,Path(ex.__file__),spec
    torch.manual_seed(f.SEED)
    head,nets,opt = a.build(*args,'cpu')
    torch.manual_seed(f.SEED)
    head0,nets0,opt0 = f.build(*args,backbone)
    assert same(head,head0)
    y = torch.randint(2,(4,25)).float()
    y[0],y[1] = 0.,1.
    group = torch.arange(4)
    for t in (1,389,390,511,779):
        batch = {'image':torch.randn(4,3601,384)}
        raw,_ = f.encode(ref,dino,batch)
        diag,paths,_ = a.step(f,d,ex,head,nets,opt,raw,y,t,True)
        f.step(head0,nets0,opt0,dino,ref,ex,d,batch,y,group,t,True)
        assert same(head,head0)
        if t<=389:
            assert all(same(h,nets['static']) for h in nets.values())
    assert all(not same(nets[x],nets[k]) for i,x in enumerate(a.ARMS) for k in a.ARMS[i+1:])
    print('PASS: paired warmup, six distinct arms, historical control, task gradients',paths)
    out = a.observe(f,d,head,nets,raw,group,True)
    assert all(torch.isfinite(v).all() for v in out.values())
    c = a.context(f,d,head,raw,out['base'][:,4:])
    x = a.normalize(raw)
    net = nets['residual']
    for mode in a.ARMS:
        a1 = net(x,head.geo,c,mode)
        a2 = net(x,head.geo,c,mode,change='swap_feedback',donor=torch.arange(3,-1,-1))
        assert torch.equal(a1['first'],a2['first'])
        assert torch.equal(a1['att2'],a2['att2'])==(mode in ('static','parallel'))
        assert torch.equal(a1['visual'],net(x,head.geo,c,mode,change='cut_context')['visual'])==(mode in ('static','without_reason'))
    assert out['residual_cos'].abs().max()<3.e-5
    assert torch.equal(out['feedback'],out['feedback_no_orth'])
    with torch.no_grad():
        net.null.copy_(torch.linspace(-12,12,16).view(2,8))
        b = net(torch.zeros_like(x),head.geo,c,'residual')
        assert not any(b[field].any() for field in ('visual','pair','evidence'))
        v = net.values.clone()
        net.values.zero_()
        b = net(x,head.geo,c,'residual')
        assert not any(b[field].any() for field in ('visual','pair','evidence'))
        net.values.copy_(v)
        x0,w0 = x[:,:17],torch.randn(4,8,17).softmax(-1)
        g0 = torch.randn(4,8,3).softmax(-1)
        slow = torch.einsum('bnlc,lcd,bqn,bql->bqd',x0.reshape(4,17,3,384),v,w0,g0)
        assert torch.allclose(a.by_layer(x0,w0,g0,v),slow,atol=1.e-5,rtol=1.e-5)
    print('PASS: value-only and full nulls, feedback swaps, condition firewalls, exact folded operator, params',
          sum(p.numel() for p in net.parameters()))


if __name__=='__main__':
    test()
