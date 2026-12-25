"""Require exact historical control and explanation invariance in a factorial optimizer."""
from pathlib import Path
from types import SimpleNamespace

import torch
import ci28_fork as f
import ci28_factor as a
import ci28_demand as d
import ci28_exchange as ex
import ci28_fcrd as ref
from test_ci28_fork import Tiny


def same(left,right):
    return all(torch.equal(t,right.state_dict()[k]) for k,t in left.state_dict().items())


def test(paired=False):
    torch.set_num_threads(3)
    torch.manual_seed(f.SEED)
    backbone=Tiny().eval().requires_grad_(False)
    dino=SimpleNamespace(backbone=backbone)
    spec=dict(counts=[1.]*16,priors=[.25]*25)
    inputs=d,ex,ref,Path(ex.__file__),spec,backbone
    torch.manual_seed(f.SEED)
    head,nets,opt=a.build(f,*inputs,paired_math=paired)
    torch.manual_seed(f.SEED)
    head0,nets0,opt0=f.build(*inputs)
    assert same(head,head0) and all(same(k,nets0['dispute']) for k in nets.values())
    y=torch.randint(2,(4,25)).float()
    y[0],y[1]=0.,1.
    g=torch.arange(4)
    inc=torch.randn(4,4,requires_grad=True)
    old=torch.randn(4,4,requires_grad=True)
    own=a.own_loss(old,inc,y[:,:4])
    for j in range(4):
        grad,base=torch.autograd.grad(own[j],(inc,old),retain_graph=True,allow_unused=True)
        assert base is None and not grad[:,torch.arange(4)!=j].any()
        assert ((grad[:,j]*(2*y[:,j]-1))<0).all()
    print('PASS: isolated marginal loss, no off-diagonal or primary gradient')
    for t in (1,390,391,450,779):
        batch={'image':torch.randn(4,3601,384)}
        f.step(head0,nets0,opt0,dino,ref,ex,d,batch,y,g,t,True)
        diag,rows=a.step(f,d,ex,ref,head,nets,opt,dino,batch,y,g,t,True)
        assert same(head,head0) and same(nets['original'],nets0['dispute'])
        if paired:
            assert same(nets['original'],nets['twin'])
        assert all(same(n.r,nets0['dispute'].r) for n in nets.values())
        if t>389:
            assert all(diag[k].shape==(14,) and torch.isfinite(diag[k]).all() for k in a.ARMS)
        if t>390:
            assert all(min(v['action_reject_own'])>0. for v in rows.values())
    assert all(not same(nets[x],nets[k]) for i,x in enumerate(a.ARMS) for k in a.ARMS[i+1:])
    raw,h=f.encode(ref,dino,batch)
    out,idx=a.views(f,d,head,nets,raw,h,backbone.norm,g,True)
    before=f.views(d,head0,nets0,raw,h,backbone.norm,g,True)
    assert torch.equal(before['chosen'],idx) and torch.equal(before['dispute'],torch.cat([out['original'],out['reasons']],1))
    assert torch.equal(before['no_private'],out['original_cut']) and torch.equal(before['donor'][:,:4],out['original_donor'])
    print('PASS: historical branch, first head, all 21 reason logits and addresses exactly preserved; four distinct arms')


if __name__=='__main__':
    test()
    test(True)
