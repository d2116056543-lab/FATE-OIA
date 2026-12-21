import unittest
import numpy as np
from fate_oia.engine.ci26_pair_gap import effect


class PairGapTest(unittest.TestCase):
    def test_shared_support_does_not_require_two_errors(self):
        p = np.array([[.6,.4],[.4,.4],[.6,.6],[.4,.6]])
        y = np.ones_like(p,dtype=bool)
        d = np.ones_like(p)
        g = np.array([1,1,0,1],dtype=bool)
        r = effect(y,p,d,d*0,d*.5,g,(p<.5)&g[:,None])
        self.assertEqual(r['planned']['both_approved'],1)
        self.assertEqual(r['planned']['controlled_needs_one'],2)
        self.assertEqual(r['planned']['both_controlled'],4)
        self.assertEqual(r['planned']['both_correct_edits'],1)
        self.assertGreater(min(r['planned']['pair_mean_bce_advantage_vs_wrong']),0)

    def test_control_equality_and_invalid_approval(self):
        d = np.ones((2,2))
        g = np.ones(2,dtype=bool)
        r = effect(d,d*.6,d,d,d*.5,g,d<0)
        self.assertEqual(r['planned']['both_controlled'],0)
        self.assertEqual(r['planned']['pair_mean_bce_advantage_vs_wrong'],[0.,0.])
        with self.assertRaises(ValueError):
            effect(d,d*.6,d,d,d*.5,g,d>0)
