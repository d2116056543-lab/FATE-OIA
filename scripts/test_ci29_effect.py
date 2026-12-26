import unittest

import numpy as np

from ci29_effect import interventions, margins, score, source_groups
from ci29_rgb_audit import measurement
from ci29_signal import matched, predictions


class Contract(unittest.TestCase):
    def test_score_control_excludes_evaluation_fold(self):
        rng = np.random.default_rng(29051)
        b = rng.normal(size=(100, 25))
        f = np.arange(len(b)) % 5
        target = b*1.2 + .3
        ref = predictions(b, target, f)
        for key in ['same_score', 'all_scores']:
            np.testing.assert_allclose(ref[key], target, atol=1e-12)
        target[f == 4] += 2000
        edit = predictions(b, target, f)
        for key in ref:
            np.testing.assert_array_equal(ref[key][f == 4], edit[key][f == 4])

    def test_conditional_pairs(self):
        base = np.tile(np.array([.12, .13, .14, .15, -.15, .25])[:, None], (1, 25))
        truth = np.zeros_like(base, dtype=bool)
        truth[0] = True
        groups = np.array([0, 0, 2, 3, 4, 5])
        fold = np.array([0, 0, 1, 0, 0, 0])
        m = matched({'score':base,'tie':base*0},base,truth,groups,fold,.1)
        self.assertEqual(m['pairs'], [1]*25)
        self.assertEqual(m['pooled'], {'score':[0.,0.],'tie':[.5,.5]})

    def test_no_change_and_own_boundary(self):
        b = np.full((3, 25), -.15)
        old = np.full((3, 7, 25), -.25)
        old[0, 0, 2] = .55
        old[1, 4, 9] = -1.25
        values, gates = interventions(b, old)
        self.assertEqual(gates['cross'], [1, 0])
        self.assertGreater(values['cross_flip'][0, 2], 0.)
        self.assertGreater(values['cross'][1, 9], 0.)
        self.assertEqual(values['cross_flip'][1, 9], b[1, 9])
        np.testing.assert_array_equal(values['cross'][2], b[2])
        np.testing.assert_allclose(margins(np.array([.5, .8]), np.array([.5, .8])), 0., atol=1e-15)

    def test_groups(self):
        names = [f'{i:02}_image' for i in range(12)]
        names[7] = '00_second'
        g = source_groups(names)
        self.assertEqual(len(set(g)), 5)
        self.assertEqual(g[3], g[10])
        names[3] = '00_invalid'
        with self.assertRaises(ValueError):
            source_groups(names)

    def test_scores_with_tied_predictions(self):
        y = np.tile(np.array([True, False, True, False])[:, None], (1, 25))
        z = np.zeros_like(y, float)
        b, classes, m = measurement(y, z, np.zeros(25))
        self.assertTrue(b.all())
        np.testing.assert_array_equal(classes['ap'], .5)
        np.testing.assert_allclose(m, [2./3.]*4)
        counts = np.r_[(b & y).sum(0), b.sum(0) + y.sum(0)]
        np.testing.assert_allclose(score(counts), m[::2])


if __name__ == '__main__':
    unittest.main()
