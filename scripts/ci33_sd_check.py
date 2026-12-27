"""Identity, isolation, geometric, derivative and deploy-time checks before the SD pilot."""
from types import SimpleNamespace
import torch
from torch import nn
import ci28_demand as addon
import ci28_exchange as exchange
import ci28_fcrd as source
import ci33_sd as sd


def run():
    torch.manual_seed(9138);torch.set_num_threads(2)
    p=SimpleNamespace(mod=SimpleNamespace(addon=addon,exchange=exchange))
    f=addon.Field(exchange.Field(torch.rand(25)*.6+.2,torch.ones(16)/16,source.polarities()))
    h=nn.ModuleDict({'field':f,'detail':sd.old.Witness()})
    nets=sd.build(h,True);n=3;g=torch.arange(n).repeat(2)
    x=torch.randn(n*2,3,3600,384);raw=source.reducer(x)
    torch.testing.assert_close(sd.grid(raw.flatten(1,2).transpose(1,2)),x.transpose(2,3).reshape(n*2,1152,45,80),rtol=0,atol=0)
    flipped=source.reducer(x.reshape(n*2,3,45,80,384).flip(3).flatten(2,3))
    assert torch.equal(sd.cells(sd.grid(raw.flatten(1,2).transpose(1,2)).flip(-1)),flipped.flatten(1,2).transpose(1,2))
    y=(torch.rand(n,25)>.55).float();y=torch.cat((y,y[:,sd.diag.dual.FLIP]))
    ref=sd.old.predict(p.mod,h,raw,'paired')[1]['z'].detach()
    for k,m in nets.items():
        loss,d,_=sd.objective(p,m,raw,y,g,k,True);loss.backward()
        assert torch.isfinite(loss) and all(v.grad is None or torch.isfinite(v.grad).all() for v in m.parameters())
        if k=='original':continue
        assert d['blocked'] and (d['outside']>0)==(k=='boundary')
        with torch.no_grad():
            m.eval();s=sd.state(m,raw,k);b=sd.branch(p.mod,m,s,k)
            z=b[0]['z'];assert torch.equal(z[:,4:],ref[:,4:])
            if k in ('scrambled','spatial'):
                assert not torch.equal(z[:,:4],ref[:,:4])
                for mode in ('off','drop3','drop7','drop12'):
                    q=sd.state(m,raw,k,mode);r=sd.branch(p.mod,m,q,k)[0]['z']
                    assert torch.equal(r[:,4:],ref[:,4:]) and not torch.equal(r[:,:4],z[:,:4])
                    if mode=='off':assert torch.equal(r,ref)
            else:assert torch.equal(z,ref)
        print(k,'params',sum(q.numel() for q in m.parameters()),'outside',d['outside'],'max_error',d['max_error'])
    print('PASS oriented geometry, identical starting read, stops, soft-boundary gradients and spatial controls')


if __name__=='__main__':run()
