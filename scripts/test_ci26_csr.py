"""Checks for the first-window trial, including deliberately corrupted controls."""
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from ci26_csr import WindowWriter, choose_window, crop_map, objective, rectangles
from ci26_csr_gate import ARMS, learn, route
from fate_oia.engine.ci26_deploy import deploy


def test_window_geometry():
    ids = torch.arange(6)
    boxes = rectangles(ids)[:, 0]
    assert boxes.tolist() == [[x, y, x+640, y+360] for y in (0, 360) for x in (0, 320, 640)]
    # Sample absolute pixel centres in a linear field, independent of the crop code.
    xx = torch.arange(1280).float().view(1, 1, 1, -1).expand(6, 1, 720, -1)
    yy = torch.arange(720).float().view(1, 1, -1, 1).expand(6, 1, -1, 1280)
    px, py = crop_map(xx, ids), crop_map(yy, ids)
    for i, (x, y, _, _) in enumerate(boxes):
        torch.testing.assert_close(px[i, 0, 0], x+3.5+torch.arange(80)*8, atol=.0002, rtol=0)
        torch.testing.assert_close(py[i, 0, :, 0], y+3.5+torch.arange(45)*8, atol=.0002, rtol=0)
    # A peak placed in the unambiguous portion of each window must select that window.
    bias = torch.zeros(6, 12, 9, 16)
    for i in range(6):
        bias[i, :, (1, 7)[i//3], (1, 7, 14)[i%3]] = 10.
        if i%3 == 1:
            bias[i, :, (1, 7)[i//3], 9] = 10.
    index, price = choose_window(bias, torch.zeros(6, 25))
    assert torch.equal(index, ids) and torch.isfinite(price).all()
    try:
        rectangles(torch.tensor([-1, 6]))
    except ValueError:
        return
    raise AssertionError('Out-of-field request accepted')


def test_zero_and_gradients():
    torch.manual_seed(417)
    dep = dict(mean=torch.randn(4), scale=torch.rand(4)+.5, coef=torch.randn(16, 4), inter=torch.randn(16),
               bits=((torch.arange(16)[:, None] >> torch.arange(4)) & 1).double(), ref=dict(f=torch.rand(25)))
    s = dict(original=torch.randn(6, 25), flip=torch.randn(6, 4))
    s['p0'] = deploy(s['original'], s['flip'], dep)
    h = WindowWriter()
    residual = torch.randn(6, 6, 2, 3, 384)
    m = torch.randn(6, 25)
    assert not h(torch.zeros_like(residual), s, dep, m).count_nonzero()
    d = h(residual, s, dep, m)
    assert d.shape == (6, 27) and d.abs().max() <= 1.5
    y = torch.randint(2, (6, 25)).float()
    for loss in objective(d, y, m, dep):
        grads = torch.autograd.grad(loss, [h.proj, h.mix, h.pole, h.interaction.weight], retain_graph=True)
        assert all(x.isfinite().all() and x.norm() > 0 for x in grads)


def test_route_is_blind():
    rng = np.random.default_rng(742)
    n = 180
    fit, rows = np.arange(120), np.arange(120, n)
    src = np.arange(n)//2
    m = rng.normal(size=(n, 25))
    data = dict(m=m, z=m-.5, p=1/(1+np.exp(.5-m)), price=rng.random((n, 6))*.001)
    data.update({key:rng.normal(size=(n, 27)) for key in ARMS})
    data['null'][:] = 0
    y = rng.random((n, 25)) < .4
    with threadpool_limits(limits=1):
        before = route(data, fit, rows, y[fit], src)
        approvals, _, _ = learn(data, fit, rows, y[fit], ARMS)
        assert not approvals['null'].any()
        for k in ARMS:
            data[k][rows] = 0.
        y[rows] = ~y[rows]
        after = route(data, fit, rows, y[fit], src)
        for a, b in zip(before, after):
            np.testing.assert_array_equal(a, b)
        approvals, _, _ = learn(data, fit, rows, y[fit], ARMS)
        assert all(not approvals[k].any() for k in ARMS)
        try:
            route(data, fit, rows, y[fit], src % 15)
        except ValueError:
            return
        raise AssertionError('Overlapping sources accepted')


if __name__ == '__main__':
    torch.set_num_threads(1)
    test_window_geometry()
    test_zero_and_gradients()
    test_route_is_blind()
    print('PASS: six windows, pixel centres, zero write, four gradient paths per task, blind routing, isolation')
