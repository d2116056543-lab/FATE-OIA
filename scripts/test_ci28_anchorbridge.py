"""Unit tests with a frozen public encoder, small synthetic images and no training data."""
import math
import os
from pathlib import Path

import torch
from torch.nn import functional as F
import ci28_anchorbridge as ab
import ci28_exchange as ex
import ci28_trunk as trunk
import ci28_demand as d
import ci28_fcrd as ref


def main():
    torch.manual_seed(282113)
    torch.set_num_threads(4)
    x=torch.linspace(-100.,100.,1001,dtype=torch.float64)
    torch.testing.assert_close((.5*F.softplus(x)).tanh(),(x-math.log(2.)).sigmoid(),atol=2.e-14,rtol=1.e-14)
    encoder=trunk.RegSmall(Path(os.environ['DINO_REG_SMALL']))
    a=encoder(torch.randn(1,3,360,640),ref)['reg12']
    raw=torch.cat([a,a.flip(2),-a,-a.flip(1),a.flip(1),a.roll(27,1)])
    y=torch.randint(2,(len(raw),25)).float()
    y[0],y[1]=0.,1.
    parent,opt=trunk.build(d,ex,ref,None,dict(counts=[1]*16,priors=[.2]*25),'cpu')
    nets,optim=ab.build(parent['reg12'])
    print('Trainable parameters',{k:sum(p.numel() for p in h.parameters() if p.requires_grad) for k,h in nets.items()})
    z=ab.predict(d,nets,raw)
    assert all(torch.equal(z['shift'],z[k]) for k in ab.ONE)
    h=nets['hard']
    pred,e0,_=ab.field(d,h,raw,'hard')
    v,r,b=ab.split(h)
    g=torch.autograd.grad(pred['energy'].sum(),v+r+b,allow_unused=True)
    assert all(t is None for t in g[:len(v+r)]) and all(t.abs().sum()>0 for t in g[len(v+r):])
    for t in (1,2,389,390,779,1556):
        _,g=ab.step(d,ex,nets,optim,raw,y,t)
        trunk.step(d,ex,parent,opt,{k:raw for k in parent},y,t)
        assert all(torch.equal(p,parent['reg12'].state_dict()[k]) for k,p in nets['base'].state_dict().items())
        assert all(torch.equal(i,j) for i,j in zip(ab.split(nets['vision'])[0],ab.split(nets['hard'])[0]))
        for h in nets.values():
            assert all(torch.equal(i,j) for i,j in zip(ab.split(h)[1],ab.split(nets['base'])[1]))
        for k in ('regret','shuffle'):
            q=g[k][4:]
            assert torch.isfinite(q).all() and (q[2]>0)==(t>389) and abs(q[5]-2./3.)<1.e-6
            assert q[6]>=-1./3. and q[7]<=1./3.
        assert (g['regret'][7]>0)==(t>389)
        assert torch.allclose(g['regret'][[4,5,6,8,9,10,11]],g['shuffle'][[4,5,6,8,9,10,11]],atol=1.e-6)
        for k in ('regret','shuffle'):
            assert all(torch.equal(i,j) for i,j in zip(nets['soft'].parameters(),nets[k].parameters()))==(t<=389)
    for size in (1,3,6):
        out=ab.predict(d,nets,raw[:size])
        assert all(torch.isfinite(p).all() for p in out.values())
    assert all(p.grad is None for p in encoder.parameters())
    print('PASS: sigmoid reduction, reference, reason and blind visual identity, detach, common teacher and warmup')


if __name__=='__main__':
    main()
