"""CPU contract checks; all samples are synthetic and are never counted as benchmark results."""
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
import ci28_demand as addon
import ci28_exchange as exchange
import ci33_binding as b


def test():
    torch.set_num_threads(3);torch.manual_seed(559)
    p=SimpleNamespace(mod=SimpleNamespace(addon=addon,exchange=exchange),tau=np.linspace(.15,.40,25))
    edges=nn.functional.one_hot(torch.tensor(b.old.OWNER),4).T.float();edges[:,15:]*=-1
    f=addon.Field(exchange.Field(torch.rand(25)*.7+.1,torch.ones(16)/16,edges))
    reference=nn.ModuleDict({'field':f,'detail':b.old.Witness()})
    models=b.build(reference);n=5;g=torch.arange(n).repeat(2);raw=torch.randn(2*n,144,25,1152)
    y=torch.randint(2,(n,25)).float();y[0,4:]=0.;y[1,:]=1.;y[2,:]=0.
    y=torch.cat([y,y[:,b.dual.FLIP]])
    warm=[]
    for k,h in models.items():
        with torch.no_grad():warm.append(float(b.objective(p,h,raw,y,g,k,False)[0]))
        loss,diag,count=b.objective(p,h,raw,y,g,k,True,True);loss.backward()
        assert count.shape==(37,) and all(torch.isfinite(t.grad).all() for t in h.parameters() if t.grad is not None)
        assert h['detail'].aq.grad.abs().sum()>0
        if k not in ('strata','unverified'):
            assert diag['quiet_blocked'] and h['detail'].proto.grad.norm()>0
        print(k,sum(t.numel() for t in h.parameters()),diag['max_error'],diag['witness'],float(loss),flush=True)
    assert len(set(warm))==1
    with torch.no_grad():
        h=models['bind'];z=b.predict(p.mod,h,raw,'bind');ix=torch.tensor([3,0,1,4,2,8,5,6,9,7])
        clone=b.predict(p.mod,h,raw[ix],'bind')
        torch.testing.assert_close(z[-1][ix],clone[-1],atol=1.e-5,rtol=1.e-5)
        aux=z[2];s=aux['edges']; assert (s[:,:15]>=0).all() and (s[:,15:]<=0).all()
        torch.testing.assert_close(aux['vote'],s@torch.nn.functional.one_hot(aux['owner'],4).float())
        for k in ('mute','pooled','misroute','add'):
            a=b.predict(p.mod,h,raw,'bind',k)
            assert not torch.equal(a[-1][:,:4],z[-1][:,:4])
            if k!='pooled':torch.testing.assert_close(a[1]['z'][:,4:],z[1]['z'][:,4:])
            if k=='mute':torch.testing.assert_close(a[1]['z'][:,:4],aux['visual'])
        eq,diff,r,empty,c=b.strata_weights(y,g,z[0],aux['owner'])
        assert not ((eq>0)&(diff>0)).any() and (eq.sum()>0 and diff.sum()>0)
        assert not b.strata_weights(y,0*g,z[0],aux['owner'])[-1].any()
        h['detail'].mu.fill_(1.e4)
        assert not b.predict(p.mod,h,raw,'bind')[2]['vote'].any()
    print('PASS shared warmup / strata / quiet isolation / exact signed path / row invariance / mute and pooling controls')


if __name__=='__main__':test()
