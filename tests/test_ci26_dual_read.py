from unittest.mock import patch

import pytest
import torch

from fate_oia.models.ci26_dual_read import dual,split_observation,task_merge
from fate_oia.models.ci26_policy import start
from test_ci26_repair import repair_fixture


@torch.no_grad()
def test_shared_observation_reproduces_both_individual_views():
    pol,s,y,ref = repair_fixture()
    st = start(s)
    ins,_,price = pol.select(s,st,0,ref)
    ins['permission'] = price['planned_permission'][:,None]
    active = torch.ones(len(y),1,dtype=torch.bool)
    before = pol.observe(s,st,0,ins,active)
    a = pol.observe(s,st,0,ins,active,'unconditional')
    b = pol.observe(s,st,0,ins,active,'compressed')
    with patch.object(pol.reader,'purchase',side_effect=AssertionError('unpaid read')):
        mixed,d = split_observation(pol,s,st,0,ins,before,ref)
    torch.testing.assert_close(mixed['proposal'],task_merge(a['proposal'],b['proposal']))
    risk = pol.steps[0].approval
    torch.testing.assert_close(d['pi'],task_merge(risk.after(s,st,ins,a),risk.after(s,st,ins,b)).sigmoid())
    assert torch.equal(mixed['content'],before['content'])
    with pytest.raises(ValueError):
        task_merge(a['proposal'],b['proposal'][...,:4])


@torch.no_grad()
def test_zero_budget_and_control_paths():
    pol,s,y,ref = repair_fixture()
    pol.navigation_ready.fill_(True)
    pol.opt['cost_per_read'] = 1.e6
    end,_ = dual(pol,s,ref)
    assert not end['spent'].any() and torch.equal(end['p'],s['p0'])
    _,fixed = pol(s,ref,counts=torch.arange(len(y))%3)
    for mode in ['no_content','displaced','preplanned']:
        st,_ = dual(pol,s,ref,fixed=fixed,mode=mode)
        assert torch.equal(st['spent'],torch.arange(len(y))%3)
        if mode=='no_content':
            assert torch.equal(st['p'],s['p0'])


@torch.no_grad()
def test_pole_positions_are_disjoint_and_moved_together():
    from fate_oia.engine.ci26_strong_probe import sites,read
    x = torch.zeros(1,4,3600)
    y = x.clone()
    x[:,:,0] = 1
    y[:,:,40] = 1
    a,b,_,_ = sites(x,y)
    assert not (a[...,None]==b[...,None,:]).any()
    assert torch.equal(a//16,b//16) and (a[...,0]!=a[...,1]).all()
    raw = torch.randn(1,3,3600,16)
    out = read(raw,a)
    assert out.shape==(1,4,96) and torch.isfinite(out).all()
