"""Test negative controls for the frozen intervention probes before interpreting any F1."""
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from ci26_native_transfer import check_geometry
from ci26_path_audit import partners
from ci26_pccd import address, intervention
from ci26_pccd_score import learn
from ci26_pccd_trial import batches
from ci26_twin import ARMS, MIRROR, measurements, propose, request, specialist


def test_support():
    torch.manual_seed(21)
    m = torch.randn(12,25)
    x = torch.randn(12,12,9,16)
    _, masks, other, overlap, _ = address(x,m)
    assert (other != torch.arange(6)[None]).all() and (overlap <= 1.00001).all()
    torch.testing.assert_close(masks.mean((2,3)), torch.full((12,6),.25))
    _, blank, _, _, score = address(x*0,m)
    assert not blank.count_nonzero() and not score.count_nonzero()
    a,b,c = torch.randn(3,12,6,4)
    torch.testing.assert_close(intervention(a+b+c,a+c,b+c,c), c*0)
    torch.testing.assert_close(intervention(a+b+c+a*b,a+c,b+c,c), a*b)


def test_holdout_and_zero():
    rng = np.random.default_rng(216)
    n = 180
    files = ['%d_%d.jpg'%(k//2,k) for k in range(n)]
    src = np.arange(n)//2
    groups = np.full(n,-1)
    for fold, rows in batches(files,133):
        assert len(np.unique(src[rows]))>1 and (groups[rows]==-1).all()
        groups[rows] = fold
    assert groups.min()==0 and (groups[::2]==groups[1::2]).all()
    fit, rows = np.arange(120), np.arange(120,n)
    m = rng.normal(size=(n,25))
    y = rng.random(size=m.shape)<.35
    d = dict(m=m,z=m-.35,original=rng.normal(size=(n,3,25)),flipped=rng.normal(size=(n,3,25)))
    donor = np.zeros((n,25),int)
    donor[rows] = rows[partners(m[rows],src[rows])]
    np.testing.assert_array_equal(MIRROR[MIRROR],np.arange(25))
    assert specialist(2)==(2,[13,14,15,19,20,21]) and specialist(24)[0]==3
    np.testing.assert_array_equal(measurements(d,2)['mirror'][:,:6],d['flipped'][:,0,[16,17,18,22,23,24]])
    d['donor'] = donor
    one = propose(d,fit,rows,y[fit],src)
    y[rows] = ~y[rows]
    two = propose(d,fit,rows,y[fit],src)
    for key in ARMS:
        np.testing.assert_array_equal(one[key]['value'],two[key]['value'])
        grant, _ = request(one[key]['value'])
        assert (grant[:,:4].sum(1)<=1).all() and (grant[:,4:].sum(1)<=1).all()
    assert not one['null']['delta'].any()
    try:
        propose(d, fit, rows, y[fit], src%10)
    except ValueError:
        pass
    else:
        raise AssertionError('Overlapping training sources accepted')
    info = dict(m=m,z=m-.35,g=rng.normal(size=(n,10)),demand=rng.normal(size=(n,6)),
                area=np.full((n,6),.25),donor=donor[:,0])
    for name in ('live','wrong','donor','local','context','full'):
        info['x_'+name] = rng.normal(size=(n,6,8))
    edits, delta = learn(info,fit,rows,y[fit])
    assert not edits['null'].any() and not delta['null'].any()
    info['x_wrong'][rows] *= -6
    edits2, delta2 = learn(info,fit,rows,y[fit])
    np.testing.assert_array_equal(delta['live'],delta2['live'])
    np.testing.assert_array_equal(edits['live'],edits2['live'])
    info['area'][rows] = 0.
    edits3, delta3 = learn(info,fit,rows,y[fit])
    assert not any(v.any() for v in (*edits3.values(), *delta3.values()))


if __name__ == '__main__':
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        check_geometry()
        test_support()
        test_holdout_and_zero()
    print('PASS: projected geometry, additive null, source folds, mirror and authorization controls')
