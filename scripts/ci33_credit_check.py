"""CPU regression for attribution, soft- versus hard-read gradients and prefix shams."""
import copy
from types import SimpleNamespace
import torch
from torch import nn
import ci28_demand as addon
import ci28_exchange as exchange
import ci33_credit as study
import ci33_boundary as boundary


def main():
    torch.manual_seed(4391);torch.set_num_threads(2)
    p=SimpleNamespace(mod=SimpleNamespace(addon=addon,exchange=exchange))
    signs=nn.functional.one_hot(torch.tensor(study.old.OWNER),4).T.float();signs[:,15:]*=-1
    field=addon.Field(exchange.Field(torch.rand(25)*.65+.12,torch.ones(16)/16,signs))
    ref=nn.ModuleDict({'field':field,'detail':study.old.Witness()})
    n=6;raw=torch.randn(n*2,144,25,1152);groups=torch.tensor([0,1,1,2,3,4]).repeat(2)
    y=(torch.rand(n,25)>.55).float();y=torch.cat((y,y[:,study.diag.dual.FLIP]))
    j=study.cross_source(groups[:n],584)
    assert torch.equal(j.sort().values,torch.arange(n*2)) and (groups[j]!=groups).all()
    assert torch.equal(j[n:],j[:n]+n)
    with torch.no_grad():
        s=study.diag.extract(p.mod,ref,raw,False);a=study.diag.read(p.mod,ref,s,s['live'])[1]['aa']
        full=boundary.attention(s,a,0)[0]['full']@s['v']
        torch.testing.assert_close(study.score(p.mod,ref,s,full),boundary.score_from_head(p.mod,ref,s,full),atol=0,rtol=0)
    for arm in study.ARMS:
        h=copy.deepcopy(ref);loss,info,stat=study.backward(p,h,raw,y,groups,arm,390,True)
        assert torch.isfinite(loss) and all(v.grad is None or torch.isfinite(v.grad).all() for v in h.parameters())
        if arm!='original':
            assert stat.shape==(12,4) and info['blocked'] and info['tail'] and (stat[3]<=stat[2]).all()
            assert (stat[5]<=stat[4]+1.e-6).all() and info['after']<=.350001
            if arm=='content':assert torch.equal(stat[6],stat[5])
            if arm=='benefit':assert torch.equal(stat[6],stat[4])
            if arm=='shuffle':torch.testing.assert_close(stat[6],stat[4])
        print(arm,float(loss),info.get('after'))
    print('PASS deployed 16-state action read, content control, gate permutation and isolated gradients')


if __name__=='__main__':main()
