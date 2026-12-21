import unittest

import numpy as np

from ci26_score_sources import ap, effects, measure, source_ci


class ScoreSourcesTest(unittest.TestCase):
    def test_tied_scores_move_as_a_block(self):
        scores = np.array([.8,.8,.6,.4])
        truth = np.array([True,False,True,False])
        self.assertAlmostEqual(ap(truth,scores),(.5+2/3)/2)
        self.assertAlmostEqual(ap(truth[::-1],scores[::-1]),(.5+2/3)/2)
        self.assertIsNone(ap(~np.ones(4,bool),scores))

    def test_scores_and_cuts_reconstruct_f1(self):
        rng = np.random.default_rng(720)
        p,q = rng.random((2,130,25))
        u,v = rng.random((2,25))
        y = p>.55
        r = effects(y,p,q,u,v)
        np.testing.assert_allclose(r['score']+r['cut'],measure(y,q>=v)-measure(y,p>=u))
        np.testing.assert_array_equal(effects(y,p,p,u,v)['score'],np.zeros(4))
        np.testing.assert_array_equal(effects(y,p,q,u,u)['cut'],np.zeros(4))

    def test_sources_not_rows_are_resampled(self):
        rng = np.random.default_rng(29)
        y,a,b = rng.random((3,61,25))>.52
        group = np.arange(61)//2
        x = source_ci(y,a,b,group,90,123)
        t = source_ci(*(np.repeat(v,2,axis=0) for v in (y,a,b,group)),90,123)
        np.testing.assert_allclose(x,t,rtol=0,atol=1.e-10)
        np.testing.assert_array_equal(source_ci(y,a,a,group,90,123),np.zeros((2,4)))


if __name__=='__main__':
    unittest.main()
