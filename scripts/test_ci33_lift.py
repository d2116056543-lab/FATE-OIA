import unittest
import numpy as np
import torch

from ci33_switchroom import bound, exhaustive_check
from ci33_lift_rgb import reflect
from ci33_lift_verify import design, estimate, auc


class LiftTest(unittest.TestCase):
    def test_switch_bounds_against_all_binary_assignments(self):
        exhaustive_check()
        y = np.eye(4, dtype=bool)
        r = bound(y, np.zeros_like(y), [y])
        self.assertEqual(r['oracle'],1.)
        self.assertEqual(r['fixed_volume_oracle'],0.)
        self.assertEqual(r['minimum_perfect_repairs'],4)

    def test_horizontal_geometry_not_raster(self):
        x=torch.zeros(4,4,3600)
        x[0,2,((3*16+1)*5+1)*5+3]=1
        y=reflect(x)
        self.assertEqual(y.nonzero().tolist(),[[2,3,((3*16+14)*5+1)*5+1]])
        for tag in ('shift','wrong','lift'):
            self.assertTrue(torch.equal(reflect(reflect(x,tag),tag),x))
        self.assertFalse(torch.equal(reflect(x,'wrong'),y))
        self.assertFalse(torch.equal(reflect(x,'shift'),y))

    def test_no_outcome_in_probe_design(self):
        n=240;rng=np.random.default_rng(110)
        d=dict(z={k:rng.normal(size=(n,25)) for k in ('live','static')},tau=np.full(25,.5),
               views={k:rng.normal(size=(n,2,25)) for k in ('live','static')},early=rng.normal(size=(n,25)),
               group=np.arange(n)//2,prob=rng.uniform(size=(n,21)),stats=None,address_stats=rng.normal(size=(n,2,4,12)))
        before=design(d,1); d['y']=rng.random((n,25))<.4
        after=design(d,1)
        for k in before:np.testing.assert_array_equal(before[k],after[k])
        self.assertEqual(before['shuffled'].shape,before['address'].shape)
        self.assertFalse(np.array_equal(before['shuffled'],before['address']))
        x=before['address']; t=d['y'][:,:4]
        a=estimate(x[:140],x[140:],t[:140]); b=estimate(x[:140],x[140:141],t[:140])
        np.testing.assert_allclose(a[0],b[0],rtol=0,atol=1.e-12)
        self.assertEqual(auc(np.array([0,1]),np.array([1.,1.])),.5)


if __name__=='__main__':unittest.main()
