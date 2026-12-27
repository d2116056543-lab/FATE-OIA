import unittest
import numpy as np
from ci33_reversal import at_volume, bridge, explain_gap, within
from ci33_mass import project


class ReversalTest(unittest.TestCase):
    def test_zero_and_full_volume_with_ties(self):
        z = np.ones((4, 3))
        m = at_volume(z, np.array([0, 2, 4]))
        np.testing.assert_array_equal(m.sum(0), [0, 2, 4])
        np.testing.assert_array_equal(m[:,1], [True, True, False, False])

    def test_disentangle_rank_and_count(self):
        s = np.repeat(np.arange(-4,4)[:,None],21,axis=1).astype(float)
        y = s>=0
        a = explain_gap(y,s,s+2,0.)['total']
        self.assertEqual(a['rank'],0.)
        self.assertLess(a['count'],0.)
        b = explain_gap(y,s,s[::-1],0.)['total']
        self.assertEqual(b['count'],0.)
        self.assertEqual(b['rank'],-1.)
        self.assertEqual(b['net'],-168)

    def test_swaps_and_multi_positive(self):
        m = bridge(dict(oo=.53,os=.51,so=.57,ss=.58))
        self.assertAlmostEqual(m['source']+m['receiver'],.05)
        a = np.tile([[0,0,0,1,1,1,1,0,0,1,1,0]],(2,1)).astype(bool)
        z = a.astype(float); z[1] = 0.
        r = within(a,z)
        self.assertEqual(r['n'],[0,0,4,4]);self.assertEqual(r['rate'],.75)

    def test_share_gradient_is_not_conservation(self):
        # Even independent logits without Adam or a shared encoder are a counterexample.
        r = np.tile([2.,-2.,.3],4)[None,:]
        adjoint = np.tile([1.,-1.,0.],4)[None,:]
        self.assertEqual(adjoint.sum(),0.)
        naive = r - .01*adjoint/(1+np.exp(-r))
        def mass(v):return np.logaddexp(0.,v).reshape(-1,4,3).sum(2)
        self.assertGreater(abs(mass(naive)-mass(r)).max(),.007)
        edges = np.zeros((4,21));edges[2,9:12]=edges[3,12:15]=1.
        edges[2,15:18]=edges[3,18:21]=-1.
        np.testing.assert_allclose(mass(project(r,naive,edges)),mass(r),rtol=0,atol=1.e-14)


if __name__ == '__main__':unittest.main()
