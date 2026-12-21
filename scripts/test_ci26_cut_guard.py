import unittest

import numpy as np

from ci26_cut_guard import guard, nested, optimize, source_oof


class CutGuardTest(unittest.TestCase):
    def test_exact_signed_change_catches_micro_tradeoff(self):
        y = np.zeros((50,3),bool)
        y[:20,0] = True
        y[0,1:] = True
        b = y.copy()
        b[:,1] = True
        b[0,2] = False
        candidate = y.copy()
        candidate[:10,2] = True
        groups = np.arange(50)%5
        info = guard(y,b,candidate,groups)
        self.assertEqual(info['selected'].tolist(),[False,True,False])
        np.testing.assert_array_equal(info['pred'][:,2],b[:,2])

    def test_order_invariance_and_absent_class_stays_anchored(self):
        rng = np.random.default_rng(62)
        p = rng.random((250,21))
        y = p>.95
        y[:,4] = False
        prior = np.full(21,.02)
        groups = np.arange(250)//2
        test = optimize(p,y,groups,prior)
        ix = rng.permutation(len(y))
        reorder = optimize(p[ix],y[ix],groups[ix],prior)
        np.testing.assert_allclose(test['cuts'],reorder['cuts'])
        self.assertFalse(test['selected'][4])
        self.assertGreater(test['selected'].sum(),0)
        self.assertGreaterEqual(test['after'][0],test['before'][0])
        self.assertGreaterEqual(test['after'][1],test['before'][1])

    def test_no_target_from_excluded_sources_in_any_fold_cut(self):
        rng = np.random.default_rng(515)
        p = rng.random((180,21))
        y = p>.8
        groups = np.arange(180)//3
        first,f = source_oof(p,y,groups)
        selected = f==1
        y[selected] = ~y[selected]
        second,g = source_oof(p,y,groups)
        np.testing.assert_array_equal(f,g)
        np.testing.assert_array_equal(first[selected],second[selected])
        self.assertFalse(set(groups[selected])&set(groups[~selected]))

    def test_nested_held_outcomes_cannot_change_acceptance(self):
        rng = np.random.default_rng(7)
        p = rng.random((160,6))
        y = p > .7
        groups = np.arange(160)//4
        prior = np.full(6,.3)
        cuts,f = nested(p,y,groups,prior)
        y[f==2] = ~y[f==2]
        other,g = nested(p,y,groups,prior)
        np.testing.assert_array_equal(f,g)
        np.testing.assert_array_equal(cuts[f==2],other[g==2])

    def test_random_joint_changes_cannot_lower_reference_metrics(self):
        rng = np.random.default_rng(97)
        for _ in range(100):
            y,b,c = rng.random((3,80,21)) < rng.random((3,1,21))
            out = guard(y,b,c,np.arange(80))
            self.assertTrue(np.all(np.subtract(out['after'],out['before']) >= -1.e-14))


if __name__=='__main__':
    unittest.main()
