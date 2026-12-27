"""Feature swap is exact; no assumption that the frozen image transformer is equivariant."""
from types import SimpleNamespace
import torch
from torch import nn
import ci28_demand as addon
import ci28_exchange as exchange
import ci28_fcrd as source
import ci33_parity as bi


def run():
    torch.manual_seed(113);torch.set_num_threads(2)
    p=SimpleNamespace(mod=SimpleNamespace(addon=addon,exchange=exchange))
    f=addon.Field(exchange.Field(torch.rand(25)*.6+.2,torch.ones(16)/16,source.polarities()))
    h=nn.ModuleDict({'field':f,'detail':bi.old.Witness()});nets=bi.build(h)
    n=4;g=torch.arange(n).repeat(2);y=(torch.rand(n,25)>.5).float()
    y[:,2:4]=torch.tensor([[0,0],[0,1],[1,0],[1,1]]);y=torch.cat((y,y[:,bi.diag.dual.FLIP]))
    x=torch.randn(n*2,3,3600,384);raw=source.reducer(x)
    flipped=source.reducer(x.reshape(n*2,3,45,80,384).flip(3).flatten(2,3))
    rig=torch.arange(3600).reshape(1,9,5,16,5).transpose(2,3).reshape(1,144,25,1).float()
    with torch.no_grad():
        left=[];right=[]
        for wrong in [False,True]:
            c,d,q=bi.match(rig,f.geo,wrong);left.append(c+d);right.append(c-d)
            assert torch.equal(torch.cat((c+d,c-d),1).flatten().sort().values,torch.arange(3600).float())
        assert torch.equal(left[0],left[1]) and (right[0]!=right[1]).all()
        u,v,_=bi.match(raw,f.geo,False);a,b,_=bi.match(flipped,f.geo,False)
        assert torch.equal(a,u) and torch.equal(b,-v)
    opt=torch.optim.AdamW(nets.parameters(),lr=.00075,weight_decay=.03)
    for k,m in nets.items():
        loss,stats,_=bi.backward(p,m,raw,y,g,k,True)
        assert torch.isfinite(loss) and all(v.grad is None or torch.isfinite(v.grad).all() for v in m.parameters())
        if k!='original':
            assert stats['blocked'] and stats['minimum_grad']>0
            if k.startswith('guard'):
                for name,v in h.named_parameters():
                    torch.testing.assert_close(dict(m.named_parameters())[name].grad,dict(nets['original'].named_parameters())[name].grad,rtol=0,atol=0)
        print(k,'loss',float(loss),'parameters',sum(v.numel() for v in m.parameters()),stats.get('swap'),stats['max_error'])
    opt.step()
    for k in ['guard','guard_sham']:
        for name,v in nets['original'].state_dict().items():assert torch.equal(v,nets[k].state_dict()[name])
    with torch.no_grad():
        for m in ['joint','guard']:
            h=nets[m];_,base,aux,_,_=bi.old.predict(p.mod,h,raw,'paired');unit=h['pair']
            keys=unit.project(*bi.match(raw,f.geo,False));v,_=unit.read(keys,aux['c'])
            for mode in bi.MODES:
                terms=unit.read(keys,aux['c'],mode)[0] if mode in ('static','no_visual','no_condition') else v
                out=bi.inject(p.mod,h,base,terms,mode)
                assert torch.equal(out['z'][:,4:],base['z'][:,4:])
                if mode=='zero':assert torch.equal(out['z'],base['z'])
                else:assert not torch.equal(out['z'],bi.inject(p.mod,h,base,v)['z'])
    for yy in [y*0,y*0+1,y[[1,2]]]:assert torch.isfinite(bi.aux_loss(torch.ones(len(yy),3),yy))
    print('PASS 1800 pairs, exact synthetic reflection, energetic difference, 7 interventions, protected updates')


if __name__=='__main__':run()
