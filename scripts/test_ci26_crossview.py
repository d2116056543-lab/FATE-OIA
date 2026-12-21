"""Test cross-view controls, veto semantics, and source independence on synthetic examples."""
import numpy as np
from threadpoolctl import threadpool_limits

from ci26_crossview import challenge, foreign
from ci26_twin import MIRROR


def negative_tests():
    rng = np.random.default_rng(221)
    m = rng.normal(0,.55,(1080,25))
    v = rng.normal(size=(len(m),3,25))
    r = rng.normal(size=v.shape)+.55*v
    x = dict(m=m,z=m-.3,original=v,flipped=r[:,:,MIRROR],hint=rng.normal(size=m.shape))
    y = m+v[:,0]+r[:,0]+rng.logistic(size=m.shape)>0
    g = np.arange(len(m))//3
    n = 900
    assert np.all(g[foreign(g)]!=g)
    edits,diag,gates = challenge(x,y[:n],g,n)
    assert all(a['supported'] for a in gates)
    assert not edits['null'].any() and not edits['cal_null'].any()
    assert edits['innov'].any() and np.any(edits['innov']!=edits['duplicate'])
    for k,d in edits.items():
        if k.startswith('cal_'):
            assert not (d & ~edits[k[4:]]).any()
        assert max(d[:,:4].sum(1))<=1 and max(d[:,4:].sum(1))<=1
    short = {k:v[:n+30] for k,v in x.items()}
    again,a,_ = challenge(short,y[:n],g[:n+30],n)
    for k,d in edits.items():
        if 'alien' not in k:
            np.testing.assert_array_equal(d[:30],again[k])
    np.testing.assert_allclose(diag['delta'][:30],a['delta'],atol=1.e-10)
    for sample,src,labels in [(x,g%20,y[:n]),(x,g,y),(dict(x,y=y),g,y[:n])]:
        try:
            challenge(sample,labels,src,n)
        except ValueError:
            continue
        raise AssertionError('Failed to block leakage')
    print('PASS cross-view calibration, source firewall, truncation, budget, veto and null',gates)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        negative_tests()
