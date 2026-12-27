"""CPU checks of mass conservation, fixed-budget swaps and counterfactual reads."""
from types import SimpleNamespace
import torch
from torch import nn
import ci28_demand as addon
import ci28_exchange as exchange
import ci33_boundary as method
from ci33_witness import Witness,OWNER


@torch.no_grad()
def run():
    torch.manual_seed(815);torch.set_num_threads(2)
    mod=SimpleNamespace(addon=addon,exchange=exchange)
    signs=nn.functional.one_hot(torch.tensor(OWNER),4).T.float();signs[:,15:]*=-1
    f=addon.Field(exchange.Field(torch.rand(25)*.7+.1,torch.ones(16)/16,signs))
    h=nn.ModuleDict({'field':f,'detail':Witness()}).eval();raw=torch.randn(6,144,25,1152)
    s=method.diag.extract(mod,h,raw,False);local,aux,_,_=method.diag.read(mod,h,s,s['live'])
    base=aux['aa'];out,stats=method.attention(s,base,0);res=method.interventions(mod,h,raw,0)
    assert set(out)==set(method.ARMS) and res['views'].shape==(3,2,25) and stats.shape==(6,4,9)
    torch.testing.assert_close(res['views'],torch.stack(local['z'].chunk(2),1),atol=0,rtol=0)
    for key in ['owned','sham','near','cap','cap_random']:
        assert torch.equal(base.sort(-1).values,out[key].sort(-1).values)
        if key in ['owned','sham','near']:assert ((out[key].gt(0)&base.gt(0)).sum(2)==72).all()
    assert torch.equal(out['cap']*base.gt(0),out['cap_random']*base.gt(0))
    assert (stats[...,7]+stats[...,8]==192).all()
    assert (out['tail']*base==0).all() and (out['tail'].gt(0).sum(2)==3504).all()
    clean=out['full']@s['v'];miss=stats[:,:,:1]
    torch.testing.assert_close(clean,(1-miss)*aux['h']+miss*(out['tail']@s['v']),rtol=1.e-4,atol=2.e-6)
    assert all(torch.isfinite(v).all() for v in res.values())
    print('PASS nine address interventions, exact native replay, mass conservation, 72+24 and 384 budgets')


if __name__=='__main__':run()
