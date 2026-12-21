import numpy as np
import pytest

from fate_oia.engine.ci26_increment import conditional_gap, diagnostics


def test_constant_bias_cannot_earn_conditional_credit_even_with_duplicate_sources():
    x = np.array([.05,.05,.01,.05,-.01,.23])
    y = np.array([1.,1.,1.,0.,1.,1.])
    g = np.array([1,1,1,2,3,4])
    v,ok = conditional_gap(x,y,x*0.-.7,g)
    assert ok.tolist()==[True]*4+[False,False]
    assert abs(v[ok].sum())<1.e-10
    v,ok = conditional_gap(x,y,2*y-1,g)
    assert np.isclose(v[ok].mean(),1.)
    assert not conditional_gap(x,y,y,g*0)[1].any()
    with pytest.raises(ValueError):
        conditional_gap(x,y,y,g,0.)


def test_common_shift_can_win_native_bce_but_lose_after_anchoring():
    y = np.zeros((20,25))
    y[::4] = 1
    m = y*0.+.05
    d = np.full((20,25,4),-.5)
    d[:,:4,:] = (y[:,:4]*2-1)[:,:,None]
    out = diagnostics(m,y,d,np.arange(20),m*0.-np.log(3.),m*0.+.5)
    assert out['action']['0']['label_gap']>0
    reason = out['reason']['mean_not_deployment']
    assert reason['native_bce_gain']>0>reason['anchor_bce_gain']
    assert abs(reason['label_gap'])<1.e-12
