import unittest
from unittest.mock import patch

import numpy as np
import torch

import ci33_depth_rgb as depth
import ci33_depth_verify as verify


class TestDepth(unittest.TestCase):
    def test_addresses_and_owner_int32(self):
        a = torch.eye(4, 3600).unsqueeze(0)
        r = torch.eye(21, 3600).unsqueeze(0)
        with patch.object(depth, 'OWNER', np.asarray(depth.OWNER, dtype=np.int32)):
            cross, wrong, shift, own = depth.addresses(a, r)
        for t in (cross, wrong, shift, own):
            torch.testing.assert_close(t.sum(2), torch.ones(1, 25))
        torch.testing.assert_close(own, torch.cat((a, r), 1))
        self.assertEqual(cross[0, 4+12, 3], 1.)
        self.assertEqual(wrong[0, 4+12, 2], 1.)
        self.assertEqual(shift[0, 4+12, 203], 1.)
        torch.testing.assert_close(cross[0, 2], r[0, [9, 10, 11, 15, 16, 17]].mean(0))

    def test_streamed_ridge_matches_centered_solution(self):
        rng = torch.Generator().manual_seed(188)
        x = torch.randn(20, 3, 7, generator=rng, dtype=torch.double)
        target = torch.randn(20, 3, generator=rng, dtype=torch.double)
        m = depth.CenteredProbe()
        for a,b in [(0, 3), (3, 17), (17, 20)]:
            m.add({'test': x[a:b]}, target[a:b])
        m.fit()
        self.assertFalse(m.sums)
        obs = m.apply({'test': x})['test']
        for j in range(3):
            z = x[:, j] - x[:, j].mean(0)
            yy = target[:, j] - target[:, j].mean(0)
            gram = z.T @ z
            w = torch.linalg.solve(gram + .1*gram.trace()*torch.eye(7, dtype=x.dtype), z.T @ yy)
            np.testing.assert_allclose(obs[:, :, j], (z@w).reshape(2, 10).T.numpy(), atol=1.e-12, rtol=0.)

    def test_all_controls_required(self):
        row = dict(equal_tp=[5, 2], f1=[.757, .78, .51, .64])
        base = [.754, .77, .505, .63]
        c = {k: dict(tp=3, p=.049) for k in verify.CONTROLS}
        self.assertTrue(all(verify.verdict(row, base, c).values()))
        c['old']['p'] = .05
        self.assertFalse(verify.verdict(row, base, c)['controls'])
        row['equal_tp'][1] = 1
        self.assertFalse(verify.verdict(row, base, c)['reasons'])

    def test_reason_changes_also_move_actions(self):
        rng = np.random.default_rng(44)
        x = rng.normal(size=(10, 2, 25))
        w = np.eye(4)[depth.OWNER].T
        w[:, 15:] *= -1.
        z = verify.dec.signed_readout(x[:, 0], x[:, 1], w, np.full(25, .5))
        np.testing.assert_allclose(verify.message(x, w), z[:, :4]-verify.dec.combine(x[:, 0], x[:, 1]), atol=2.e-12)


if __name__ == '__main__':
    unittest.main()
