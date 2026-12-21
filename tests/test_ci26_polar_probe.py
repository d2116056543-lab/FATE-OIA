from types import SimpleNamespace

import pytest
import torch

from fate_oia.engine.ci26_polar_probe import fit, measurements, statistics, subsets, summarize
from test_ci26_residual import residual_fixture


def test_post_read_direction_retains_information_cancelled_by_contrast():
    y = (torch.arange(32)%2).float()[:,None].expand(-1,25)
    context = (torch.arange(32)//2).float()[:,None,None].expand(-1,25,1)
    poles = y[...,None,None,None].expand(-1,25,2,3,2).clone()
    poles[...,1] = context[...,None]
    x = summarize(poles)
    assert x['hp'].count_nonzero()==x['dc'].count_nonzero()==0
    w = fit(statistics(context,y,x,torch.ones_like(y)))
    assert (w['split_poles'][:,::2]>0).all()
    assert torch.allclose(w['split_poles'][:,1::2],torch.zeros_like(w['split_poles'][:,1::2]),atol=1.e-6)
    assert (w['hp']==0).all()


def test_fit_does_not_depend_on_batch_order():
    torch.manual_seed(8)
    c,y,x,w = torch.randn(37,4,3),torch.rand(37,4),torch.randn(37,4,15),torch.rand(37,4)
    def stats(sl):
        return statistics(c[sl],y[sl],{'poles':x[sl]},w[sl])
    a,b = stats(slice(None,13)),stats(slice(13,None))
    torch.testing.assert_close(fit(stats(slice(None)))['poles'],fit({k:a[k]+b[k] for k in a})['poles'])


def test_no_other_frame_from_fitted_source_can_enter_holdout():
    ds = SimpleNamespace(samples=[SimpleNamespace(file_name=n) for n in ['a_1.jpg','a_3.jpg','b_1.jpg','c_1.jpg']])
    assignment = dict(proposal=['a_1.jpg'],approval=[],route=['c_1.jpg'],C=[])
    assert subsets(ds,dict(proposal=[1,2],route=[3]),assignment)==([2],[3])
    with pytest.raises(ValueError):
        subsets(ds,dict(proposal=[2],route=[1]),assignment)


@torch.no_grad()
def test_all_readout_variants_share_the_same_spatial_footprint_and_zero_state():
    pol,s,y,ref = residual_fixture()
    s['raw'] = s['detail'].clone()
    initial = s['p0'].clone()
    m,risk,c,x = measurements(pol,s)
    assert m.shape==risk.shape==y.shape and c.shape==(*y.shape,27)
    assert torch.equal(initial,s['p0'])
    for name in ('hp','dc','moved','split_layers','split_poles','positive','negative'):
        assert torch.equal(x['native_'+name],x['conditioned_'+name])
    assert x['native_split_poles'].shape==(*y.shape,2*3*384)
