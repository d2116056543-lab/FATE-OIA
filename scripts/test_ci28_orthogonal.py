"""Executable sign, ownership, address and energy invariants for second-look selection."""
import copy
from pathlib import Path

import torch
import ci28_demand as d
import ci28_exchange as ex
import ci28_fcrd as ref
import ci28_orthogonal as o


def test():
    torch.set_num_threads(2)
    torch.manual_seed(4405)
    b=4
    axis=torch.randn(b,4,128,dtype=torch.double)
    x=torch.randn(b,1,56,128,dtype=torch.double)
    p=o.remove_axis(x,axis)
    torch.testing.assert_close((p*axis.unsqueeze(-2)).sum(-1),torch.zeros_like(p[...,0]),atol=1.e-10,rtol=0.)
    torch.testing.assert_close(o.remove_axis(x,axis*0),x.expand_as(p))
    torch.testing.assert_close(o.remove_axis(p,axis),p)
    live=torch.tensor([[2.,1.,1.,3.]])
    alt=torch.tensor([[1.,3.,1.,1.]])
    foreign=torch.tensor([[1.,2.,2.,0.]])
    other=torch.tensor([[2.,2.,1.,0.]])
    c=o.credit(live,alt,foreign,other)
    assert c.tolist()==[[-1.,1.,0.,0.]] and torch.equal(c,-o.credit(alt,live,other,foreign))
    s=torch.zeros(1,4,3,requires_grad=True)
    left=torch.tensor([0,1]).expand(1,4,2)
    right=torch.tensor([1,2]).expand(1,4,2)
    g=torch.autograd.grad(o.selector_loss(s,left,right,c),s)[0]
    assert g[0,0,0]>0 and g[0,0,2]<0 and g[0,1,0]<0 and g[0,1,2]>0
    assert not g[:,:,1].any() and not g[:,2:].any()
    assert o.selector_loss(s,left,left.flip(-1),c)==0
    print('PASS: orthogonality, zero axis, alt wins when live worse than foreign, repeated-set neutrality')
    head=d.build(ex,Path(ex.__file__),torch.full((25,),.3),torch.full((16,),1/16.),ref.polarities())['open']['field']
    raw=torch.randn(b,144,25,1152,requires_grad=True)
    a=o.first_view(head,raw)
    z=head(raw)
    torch.testing.assert_close(a.reshape(b,4,144,25).sum(-1),z['att'][:,:4])
    y=torch.randint(2,(b,25)).float()
    y[0],y[1]=0.,1.
    w=o.pair_weights(z['z'][:,:4].detach(),y[:,:4])
    assert torch.equal(w,w.transpose(0,1))
    off=z['energy'].detach().double()
    for j in range(4):
        shift=torch.randn(b,1,dtype=torch.double)
        effect=d.marginal(off+shift*head.states[:,j],head.states)-d.marginal(off,head.states)
        torch.testing.assert_close(effect[:,j],shift.flatten(),rtol=1.e-10,atol=1.e-10)
    print('PASS: first read recovered and action-specific log odds identity including coupled states')
    noise=tuple(-torch.empty(b,4,3600).exponential_().log() for _ in range(2))
    donor=torch.arange(b).roll(1)
    init=o.SecondRead()
    for mode in o.ARMS:
        net=copy.deepcopy(init)
        opt=torch.optim.AdamW(net.parameters(),lr=.001)
        with torch.no_grad():
            v,u=net.scene(raw,a)
            score=net.route(v,u,a,head.geo,mode)
            idx,other=o.candidates(score,*noise,1.)
            assert idx.shape==(b,4,64) and torch.equal(idx,score.topk(64,-1).indices)
            assert not net.consume(v,u,idx,mode)[0].any()
        for step in range(3):
            opt.zero_grad(set_to_none=True)
            loss,diag=o.train_second(d,net,raw,a,head,z,y,donor,noise,.4,mode)
            loss.backward()
            assert torch.isfinite(diag).all() and raw.grad is None and all(t.grad is None for t in head.parameters())
            assert net.gain.grad.norm()>0
            if step:
                assert net.key.weight.grad.norm()>0 and net.proj.weight.grad.norm()>0
                assert (net.cond.grad is None)==(mode=='static')
                if mode!='static':
                    assert net.cond.grad.norm()>0
            opt.step()
        with torch.no_grad():
            assert not net.consume(v*0,u,idx,mode)[0].any()
            changed=net.route(v,u.roll(1,0),a,head.geo,mode)
            original=net.route(v,u,a,head.geo,mode)
            assert torch.equal(changed,original)==(mode=='static')
    print('PASS: image-conditioned queries, isolated first pass and visual gradients, no gain at zero content')


if __name__=='__main__':
    test()
