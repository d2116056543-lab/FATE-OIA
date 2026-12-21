import unittest

import numpy as np

from ci26_pair_license import fit, edit, ask, crossed


class LicenseTests(unittest.TestCase):
    def test_no_estimate_from_source_duplicates_or_wrong_sign(self):
        y = np.tile(np.arange(160)[:,None]%2,(1,25)).astype(bool)
        m = np.full(y.shape,.2)
        x = y.astype(float)*2-1
        g = np.arange(len(y))
        self.assertTrue((fit(m,x,y,g)['scale']>0).all())
        self.assertFalse(fit(m,-x,y,g)['scale'].any())
        self.assertFalse(fit(m,x,y,g*0)['scale'].any())
        self.assertFalse(fit(m,y*0.,y,g)['scale'].any())

    def test_sign_symmetry_and_zero_identity(self):
        d = np.linspace(-1.5,1.5,25)[None,:]
        w = np.full(25,4.)
        self.assertTrue((np.abs(edit(d,w))<=1.5).all())
        np.testing.assert_array_equal(edit(-d,w),-edit(d,w))
        np.testing.assert_array_equal(edit(d*0,w),d*0)
        np.testing.assert_array_equal(edit(d,np.ones(25)),d)

    def test_pre_read_budget_and_stop(self):
        m = np.ones((15,25))*.3
        gains = np.zeros((25,2,4))
        self.assertFalse(ask(m,gains).any())
        gains[[1,4,10],1,0] = [.2,.3,.4]
        got = ask(m,gains)
        self.assertTrue(got[:,[1,10]].all())
        self.assertTrue((got.sum(1)==2).all())
        self.assertFalse(ask(-m,gains).any())
        self.assertFalse(ask(m*10,gains).any())

    def test_no_crossing_no_permission(self):
        rng = np.random.default_rng(911)
        m = rng.uniform(-.7,.7,(120,25))
        y = rng.random(m.shape)>.5
        self.assertFalse(crossed(m,np.zeros_like(m),y).any())
        self.assertFalse(crossed(m,-2*m,m>=0).any())


if __name__=='__main__':
    unittest.main()
