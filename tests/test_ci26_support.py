import unittest
import numpy as np

from fate_oia.engine.ci26_support import compare, interval


class SupportTests(unittest.TestCase):
    def test_continuous_support_is_not_a_flip(self):
        y = np.array([[1, 0], [0, 1], [0, 0]])
        base = np.array([[.7, .2], [.7, .7], [.6, .6]])
        live = np.array([[.8, .1], [.3, .8], [.1, .1]])
        cut = np.full_like(base, .5)
        r = compare(y, cut, base, live, base, ['a', 'b', 'b'], reps=40)
        self.assertEqual(r['both_support_by_edits'], [1, 1, 1])
        self.assertEqual(r['corrected'], [2, 1])
        self.assertEqual(r['sources'], 2)
        self.assertEqual(compare(y, cut, base, live, live, ['a']*3, 20)['both_support'], 0)

    def test_sham_win_not_counted_as_evidence(self):
        y = np.array([[1, 1]])
        base = np.array([[.7, .7]])
        r = compare(y, base, base, base-.1, base-.2, ['a'], 20)
        self.assertEqual(r['both_support'], 0)
        self.assertEqual(r['harmed'], [1, 1])
        with self.assertRaises(ValueError):
            compare(y, base, base, base+1., base, ['a'], 20)

    def test_cluster_bootstrap_keeps_whole_source(self):
        x = np.array([[.9, -.4], [-.9, .4]])
        np.testing.assert_allclose(interval(x, ['same', 'same'], 50), 0.)
