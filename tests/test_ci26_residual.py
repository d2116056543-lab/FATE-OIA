from pathlib import Path

import pytest
import torch
import yaml

from fate_oia.engine.ci26_learn import activate, order, stage_loss
from fate_oia.engine.ci26_residual import conditioned, disjoint_sites, swap_loss
from fate_oia.models.ci26_policy import start
from test_ci26_repair import repair_fixture


def residual_fixture():
    policy,s,y,ref = repair_fixture()
    policy.repair.update(yaml.safe_load(Path('configs/ci26_residual.yaml').read_text(encoding='utf8')))
    return policy,s,y,ref


def test_cross_fit_cannot_move_deployment_cuts_or_leak_gradient():
    m = torch.rand(4,25,requires_grad=True)
    p = torch.rand(4,2,25,requires_grad=True)
    saved = m.detach().clone()
    z = conditioned(m,p)
    assert not z.requires_grad and torch.equal(m,saved)
    torch.testing.assert_close(z,p[:,0]+m*p[:,1])
    with pytest.raises(ValueError):
        conditioned(m,None)


def test_control_preserves_paid_footprint_but_cannot_share_a_cell():
    pol,s,y,ref = residual_fixture()
    menu = pol.menu(s,start(s),0)
    for epoch in (1,2,3):
        cells,sites = disjoint_sites(pol.reader,menu,epoch)
        assert not (cells[...,None]==menu['centers'][:,:,None]).any()
        assert (cells[...,0]!=cells[...,1]).all()
        assert torch.equal(sites-pol.reader.center[cells],menu['sites']-pol.reader.center[menu['centers']])
        points = sites[...,None]+pol.reader.offset
        assert (points//80//5*16+points%80//5==cells[...,None]).all()


def test_matched_evidence_comparison_requires_different_sources_and_opposite_labels():
    pol,s,y,ref = residual_fixture()
    st = start(s)
    menu = pol.menu(s,st,0)
    obs = pol.observe(s,st,0,menu,menu['legal'])
    source = torch.arange(len(y))
    def pairs(labels,src):
        return swap_loss(pol.steps[0].proposal,menu,obs,torch.zeros_like(y),labels,src,.1)[1]['pairs']
    assert pairs(y,source*0)==0 and pairs(y*0,source)==0
    y[0] = 1
    y[1] = 0
    assert pairs(y,source)==len(y)*100


def test_residual_stage_gradients_and_locked_address_replay():
    pol,s,y,ref = residual_fixture()
    schedule = order(pol.opt)
    assert len(schedule)==13 and len(set(schedule))==13
    anchor = torch.stack((torch.zeros_like(y),torch.ones_like(y)),1)
    for t in (0,1):
        for name in ('predict','proposal','realign','write'):
            params = activate(pol,t,name)
            step = pol.steps[t]
            frozen = {k:p.detach().clone() for k,p in step.proposal.nominate.named_parameters()}
            loss,info,events = stage_loss(pol,s,ref,t,name,y,torch.arange(len(y)),1,anchor)
            assert torch.isfinite(loss) and events['sites'].shape==(len(y),100,2)
            loss.backward()
            assert all(p.grad is None for p in pol.parameters() if not p.requires_grad)
            assert any(p.grad is not None and p.grad.norm()>0 for p in params)
            assert all(p.grad is None or p.grad.isfinite().all() for p in params)
            if name in ('realign','predict'):
                assert step.predict.mean[-1].weight.grad.norm()>0 and 'pair_mse' in info
            if name=='proposal':
                assert step.proposal.nominate.poles.weight.grad.norm()>0
            if name=='write':
                assert 'content_gain' in info and step.proposal.write.weight.grad.norm()>0
            torch.optim.SGD(params,lr=.01).step()
            if name in ('realign','write'):
                assert all(torch.equal(frozen[k],p) for k,p in step.proposal.nominate.named_parameters())
