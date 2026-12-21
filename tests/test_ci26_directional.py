import pytest
import torch

from fate_oia.engine.ci26_directional import experiment, protected_write, reason_only
from fate_oia.engine.ci26_node_replay import arms
from test_ci26_node_replay import fixture


@torch.no_grad()
def test_reason_only_routes_keep_original_action_calibration():
    pol,s,ref,head = fixture()
    edited = head(s,pol)
    masked = reason_only(s,edited)
    for key in ('p0','original'):
        assert torch.equal(masked[key][:,:4],s[key][:,:4])
        assert torch.equal(masked[key][:,4:],edited[key][:,4:])
    out = experiment(pol,s,ref,head)
    old = arms(s,pol,ref,head)
    assert torch.equal(out['reader'],old['reader'])
    assert torch.equal(out['delayed'],old['reader_defer'])
    assert torch.equal(out['protect'][:,:4],old['reader_defer'][:,:4])
    assert torch.equal(out['protect_cost'],old['reader_defer_cost'])
    assert torch.equal(out['no_content'],masked['p0'])
    assert torch.equal(out['orig'],s['p0'])


def test_write_blocks_both_decisions_even_after_undo():
    p = torch.zeros(2,25)
    grant = torch.zeros((2,1,25),dtype=torch.bool)
    grant[0,0,8] = True
    later = torch.zeros_like(grant)
    later[1,0,11] = True
    first = dict(decision=dict(approved=grant))
    second = dict(decision=dict(approved=later))
    y = protected_write(p,torch.ones_like(p),first,second)
    assert (y[:,:4]==0).all() and y[0,8]==0 and y[1,11]==0 and y.sum()==40
    with pytest.raises(ValueError):
        protected_write(p,torch.ones(1,25),first,second)


@torch.no_grad()
def test_disabled_node_changes_neither_route_nor_prediction():
    pol,s,ref,head = fixture()
    head.gate.zero_()
    out = experiment(pol,s,ref,head)
    for k in ('protect','early','reverse'):
        assert torch.equal(out[k],out['delayed'])
    assert torch.equal(out['early_cost'],out['delayed_cost'])
