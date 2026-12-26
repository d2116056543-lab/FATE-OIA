"""Synthetic CPU invariants only. No BDD-OIA accuracy is computed here."""
from types import SimpleNamespace
import torch
from torch import nn
import ci28_demand as addon
import ci28_exchange as exchange
import ci33_witness as study


def test_contract():
    torch.manual_seed(2091);torch.set_num_threads(3)
    p=SimpleNamespace(mod=SimpleNamespace(addon=addon,exchange=exchange))
    edge=nn.functional.one_hot(torch.tensor(study.OWNER),4).T.float();edge[:,15:]*=-1
    f=addon.Field(exchange.Field(torch.rand(25)*.7+.1,torch.ones(16)/16,edge))
    h=nn.ModuleDict({'field':f,'detail':study.Witness()})
    n=4;raw=torch.randn(2*n,144,25,1152);groups=torch.arange(n).repeat(2)
    a=torch.tensor([[0.,1.,1.,0.],[0.,1.,0.,1.],[1.,0.,1.,1.],[1.,0.,0.,0.]])
    y=torch.cat([a,torch.randint(2,(n,21)).float()],1);y=torch.cat([y,y[:,study.dual.FLIP]])
    for arm in study.ARMS:
        h.zero_grad(set_to_none=True)
        loss,info,counts=study.objective(p,h,raw,y,groups,arm,True,True);loss.backward()
        assert all(torch.isfinite(v.grad).all() for v in h['detail'].parameters() if v.grad is not None)
        print(arm,info['max_error'],info['action_from_witness'],info['action_query'],float(loss))
    with torch.no_grad():
        ref=study.predict(p.mod,h,raw,'paired')[3]
        ix=torch.tensor([2,0,3,1,6,4,7,5]);ordered=study.predict(p.mod,h,raw[ix],'paired')[3]
        torch.testing.assert_close(ref[ix],ordered,atol=1.e-5,rtol=1.e-5)
        for mode in ('pooled','no_visual','no_cond','misroute'):
            alt=study.predict(p.mod,h,raw,'paired',mode)[3]
            assert not torch.equal(alt[:,:4],ref[:,:4]),mode
        _,_,counts=study.objective(p,h,raw,y,groups*0,'paired',True,False)
        assert torch.count_nonzero(counts)==0
    t=torch.tensor([[-10.],[10.]],requires_grad=True)
    study.compare(t,torch.tensor([[[0.],[1.]],[[0.],[0.]]]),.35).backward()
    assert t.grad[0]<0<t.grad[1]
    print('Synthetic gradient, derangement, group exclusion, pairing and ablations passed.')


if __name__=='__main__':test_contract()
