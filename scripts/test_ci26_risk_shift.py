import unittest

import numpy as np

from ci26_risk_shift import cells,profile,standardize


class RiskShiftTest(unittest.TestCase):
    def test_locked_extremes_and_threshold_tie(self):
        p = np.array([[0.,1.,.5,.49]+[.5]*21])
        counts,_,_ = cells(np.zeros_like(p),p,np.full(25,.5))
        self.assertEqual(profile(counts)['act']['near']['errors'],1)
        self.assertEqual(profile(counts)['act']['far']['errors'],1)
        self.assertEqual(profile(counts)['exp']['near']['errors'],21)
        self.assertEqual(standardize(counts,counts)['act']['covered'],0.)

    def test_frequency_shift_alone_is_not_risk_shift(self):
        a = np.zeros((25,2,7,2),int)
        a[0,0,0] = [40,0]
        a[0,1,0] = [60,30]
        b = a.copy()
        b[0,1,0] *= 3
        b[1,1,0] = [60,60]
        self.assertNotEqual(profile(a)['act']['all']['rate'],profile(b)['act']['all']['rate'])
        result = standardize(a,b)['act']
        self.assertEqual(result['difference'],0.)
        self.assertAlmostEqual(result['covered'],220/280)
        b[0,1,0,1] = 112
        self.assertAlmostEqual(standardize(a,b)['act']['difference'],.1)

    def test_invalid_probability_is_rejected(self):
        with self.assertRaises(ValueError):
            cells(np.ones((2,25)),np.full((2,25),np.nan),np.full(25,.5))


if __name__=='__main__':
    unittest.main()
