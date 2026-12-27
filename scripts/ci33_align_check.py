"""Exercise the actual training code using synthetic targets. Not an accuracy result."""
import copy
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
import ci28_demand as addon
import ci28_exchange as exchange
import ci33_align as m
import ci33_spatial as spatial


def exercise():
    torch.manual_seed(9385);torch.set_num_threads(3)
    p=SimpleNamespace(mod=SimpleNamespace(addon=addon,exchange=exchange),tau=np.ones(25)*.32)
    signs=nn.functional.one_hot(torch.tensor(m.old.OWNER),4).T.float();signs[:,15:]*=-1
    f=addon.Field(exchange.Field(torch.rand(25)*.7+.1,torch.ones(16)/16,signs))
    model=nn.ModuleDict({'field':f,'detail':m.old.Witness()});spatial.geometry(f.geo)
    n=8;raw=torch.randn(n*2,144,25,1152);y=torch.zeros(n,25);groups=torch.arange(n).repeat(2)
    y[:3,:4]=1;y[:3,[4,7]]=1;y[2,[13,16]]=1;y[3:6,[19,22]]=1
    y=torch.cat((y,y[:,m.dual.FLIP]));i,j,valid,donor,wrong=m.match(y,groups,390)
    assert int(valid.sum())==24
    for z in (donor,wrong):
        assert torch.equal(z[n:],z[:n,m.routing.PI]+n)
        assert (z.gather(0,i)[valid]==z.gather(0,j)[valid]).all()
    assert (groups[wrong.gather(0,i)][valid]!=groups[i][valid]).all()
    assert (groups[wrong.gather(0,j)][valid]!=groups[j][valid]).all()
    assert not m.match(y,groups*0,390)[2].any()
    for k in m.ARMS:
        h=copy.deepcopy(model)
        if k in m.ARMS[2:]:m.attach(h)
        loss,info,s=m.objective(p,h,raw,y,groups,k,390,True);loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(s).all() and info['max_error']<1.e-5
        assert all(v.grad is None or torch.isfinite(v.grad).all() for v in h.parameters())
        if k=='shared':
            assert info['cf_norm']>0 and info['donor_l2']>0
            with torch.no_grad():
                h.eval();ss=m.routing.extract(p.mod,h,raw,False);a=m.read(p.mod,h,ss,ss['live'],k)[3]
                ss=m.routing.extract(p.mod,h,raw[[0,n]],False);b=m.read(p.mod,h,ss,ss['live'],k)[3]
                torch.testing.assert_close(a[[0,n]],b,atol=2.e-5,rtol=1.e-5)
        print(k,float(loss.detach()),info.get('donor_l2'),flush=True)
    print('PASS shared control, held-out prefix, reflection, singleton, signed readout and gradients')


if __name__=='__main__':exercise()
