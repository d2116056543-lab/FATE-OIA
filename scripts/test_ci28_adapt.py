"""Check actual gradients, control equivalence and resume, not just configured flags."""
import copy
import json
from pathlib import Path

import torch
import ci28_adapt as a
import ci28_full as full
import ci28_demand as d
import ci28_exchange as ex
import ci28_joint as j
import ci28_fcrd as ref
import ci28_saturation as st
from test_ci28_joint import Toy


def equal(left,right):
    return all(torch.equal(v,right.state_dict()[k]) for k,v in left.state_dict().items())


def test():
    torch.set_num_threads(2)
    torch.manual_seed(282113)
    seed=Path(__file__).resolve().parents[2]/'neon27/ci28_full01/manifest.json'
    spec=json.loads(seed.read_bytes()) if seed.exists() else dict(prior=[.3]*25,counts=[2]*16)
    toy=Toy().eval().requires_grad_(False)
    ix=torch.arange(4)
    images=torch.randn(4,3601,16)
    y=torch.randint(0,2,(4,25)).float()
    y[0],y[1]=0.,1.
    mods=full,d,ex,ref,j
    net=a.build(full,d,ex,ref,st,toy,spec['prior'],spec['counts'])
    old=copy.deepcopy(net)
    ev=a.evaluation_models(old)
    assert ev.eval()[a.KEY] is old['net'] and not ev[a.KEY].training
    full.check_binding(ev,st)
    trials=a.preflight(mods,net,toy,images,y,ix)
    assert equal(old,net) and trials[0]['visual'] is None and len(trials[1]['visual'])==2
    assert len(trials[0]['diag'])==14 and trials[0]['diag'][-1]==0. and trials[1]['diag'][-1]>0.
    raw=a.encode(j,ref,toy,old,images,False)
    opt=a.optimizer_for(net)
    legacy={'contrast':old['net']}
    baseline=torch.optim.AdamW(old['net'].parameters(),lr=.00075,weight_decay=.03)
    full.train_step(d,ex,ref,legacy,['contrast'],baseline,raw,y,ix,a.SEED,1,1,a.STEPS,True)
    a.step(mods,net,opt,toy,images,y,ix,1,True)
    assert equal(old,net) and equal(toy.blocks[7:11],net['tail'])
    print('PASS: preflight isolation and warm-up weights exactly match the paired original')
    def advance(m,o,t):
        _,stats,paths=a.step(mods,m,o,toy,images,y,ix,t,True)
        assert torch.isfinite(stats).all() and stats[-1]>0 and torch.tensor(paths).min()>0
    advance(net,opt,538)
    assert not equal(net['tail'],toy.blocks[7:11]) and not any(p.grad is not None for p in toy.parameters())
    assert not net['tail'].training and net['net'].training
    saved=copy.deepcopy(net.state_dict())
    snap=copy.deepcopy(opt.state_dict())
    advance(net,opt,1075)
    other=a.build(full,d,ex,ref,st,toy,spec['prior'],spec['counts'])
    other.load_state_dict(saved)
    reload=a.optimizer_for(other)
    reload.load_state_dict(snap)
    advance(other,reload,1075)
    assert equal(net,other)
    full.check_binding({'contrast':other['net']},st)
    for epoch in range(1,13):
        head,tail=a.schedule(full,epoch*537)
        assert (tail>0)==(epoch>1) and head>0
        if epoch>=4:
            assert abs(tail-.0000012)<1.e-12 and abs(head-.000075)<1.e-12
    print('PASS: both losses reach all four blocks; foreign branch isolated; identical resume and LR floor')


if __name__=='__main__':
    test()
