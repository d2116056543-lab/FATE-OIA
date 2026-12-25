"""Exact training-path checks for the asymmetric readout; no test data."""
import copy
import os
from pathlib import Path
import torch
import ci28_bass as b
import ci28_demand as d
import ci28_exchange as ex
import ci28_fcrd as ref
import ci28_full as full
import ci28_saturation as st
import ci28_splitread as a
import ci28_trunk as trunk
from test_ci28_matched import same


def test_path():
    torch.set_num_threads(4)
    torch.manual_seed(a.SEED)
    backbone=trunk.RegSmall(Path(os.environ['DINO_REG_SMALL']))
    x=backbone(torch.randn(2,3,360,640),ref)['reg12']
    raw=torch.cat((x,-x,x.flip(2),x.flip(1)))
    y=torch.randint(2,(8,25)).float()
    y[0],y[1]=0.,1.
    groups=torch.arange(8)
    mods=(full,d,ex,ref,b)
    old,op=b.build(d,ex,ref,st,dict(priors=[.2]*25,counts=[1]*16),'cpu')
    torch.manual_seed(a.SEED)
    ctl=full.make_models(d,ex,ref,st,[.2]*25,[1]*16)
    net=a.build(copy.deepcopy(ctl['contrast']['field']),b)
    assert same(net['local'],old['fixed'])
    opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=.00075,weight_decay=.03)
    base=torch.optim.AdamW(ctl['contrast'].parameters(),lr=.00075,weight_decay=.03)
    # Replay identical pilot batches with a matched clock, then check the formal clock.
    for t in (1,537,538,539,1075,6444):
        epoch=(t-1)//537+1
        lr,_=full.train_step(d,ex,ref,ctl,['contrast'],base,raw,y,groups,a.SEED,epoch,t,537,True)
        r,diag=a.step(mods,net,opt,raw,y,t)
        assert r==lr and torch.isfinite(diag).all() and same(net['field'],ctl['contrast']['field'])
        assert len(diag)==(3 if epoch==1 else 6)
        if epoch==1:
            assert same(net['local'],old['fixed'])
    out=a.views(mods,net,raw,1)
    assert all(torch.isfinite(z).all() for z in out.values())
    assert not torch.equal(out['z'][:,:4],out['no_reason_query'][:,:4])
    assert all(not torch.equal(out['z'],out[k]) for k in a.VIEWS[1:])
    assert torch.all(out['ids'].sort(-1).values.diff(dim=-1)>0)
    avg=copy.deepcopy(net).eval().requires_grad_(False)
    full.blend(avg,net,2)
    assert all(torch.equal(z,a.views(mods,avg,raw,1)[k]) for k,z in out.items())
    print('PASS: global trajectory, warmup, both task branches, counterfactual outputs, SWA. Trainable parameters:',
          sum(p.numel() for p in net.parameters() if p.requires_grad))


if __name__=='__main__':
    test_path()
