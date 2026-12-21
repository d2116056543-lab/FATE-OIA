import numpy as np
from ci26_pair_edges import association, funnel


def test_signed_partners():
    a = (np.arange(256)[:, None] >> np.arange(4)) % 2
    r = a[:, np.arange(21) % 4].copy()
    r[:, 15:] = 1-r[:, 15:]
    estimate = association(np.c_[a, r])
    assert estimate['partner'] == (np.arange(21) % 4).tolist()
    assert estimate['sign'] == [1]*15+[-1]*6


def test_joint_repair_excludes_wrong_way_and_underpowered_edits():
    y = np.asarray([[1, 0], [0, 1], [1, 0], [1, 1], [1, 1]], dtype=bool)
    m = np.array([[-1., 1.], [1., -1.], [-1., 1.], [-1., 1.], [-1., -1.]])
    d = np.array([[1., -2.], [-.2, .1], [-2., 1.], [2., -2.], [2., 2.]])
    out = funnel(y, m, d, np.zeros_like(d), np.arange(5) < 4)
    assert (out['joint_errors'], out['joint_direction'], out['joint_fix']) == (3, 2, 1)
    assert out['fixes'] == [2, 1] and out['harms'] == [0, 1]
    assert out['fix_and_harm'] == 1 and out['joint_fix_better_than_sham'] == 1
