import unittest
from unittest.mock import patch
import numpy as np

import ci33_bpe as method
import ci33_bpe_replication as trial
import ci33_bpe_transfer as transfer
import ci33_bpe_transfer_verify as verify


class Replication(unittest.TestCase):
    def test_intervention_scope(self):
        d=np.arange(2*6*25).reshape(2,6,25)+1;out=trial.candidates(d)
        np.testing.assert_array_equal(out['side_only'],out['side_reason']+out['side_action'])
        for k,v in out.items():
            if k!='full':self.assertFalse(v[:,trial.KEEP].any())
        self.assertFalse(out['side_action'][:,4:].any());self.assertFalse(out['side_reason'][:,:13].any())
        for k in ['variance','outside','mean']:
            np.testing.assert_array_equal(out[k][:,trial.SIDE],d[:,method.PLAN['arms'].index(k)][:,trial.SIDE])
        with self.assertRaises((RuntimeError,ValueError,AssertionError)):trial.candidates(d[:,:,:24])

    def test_archived_views_must_match_exactly(self):
        v=np.ones((10,2,25));old=dict(views=dict(live=v),spec={},tau=np.full(25,.5),live=v[:,0])
        with patch.object(trial.b.axis,'read',return_value=v[:,0]):
            trial.anchor(None,'cal',old,v)
            changed=v.copy();changed[3,1,8]+=1.e-12
            with self.assertRaises(AssertionError):trial.anchor(None,'cal',old,changed)
            old['live']=-v[:,0]
            with self.assertRaises(AssertionError):trial.anchor(None,'cal',old,v)

    def test_deployment_is_a_subset_of_the_pilot_operator(self):
        rng=np.random.default_rng(71);x,c=rng.random((2,113,25,4));z=rng.normal(size=(113,25))
        features=method.features(x,c,z);fit=method.Fit();fit.add(features,z,rng.random(z.shape)>.6)
        params=fit.solve();expected=method.apply(features,params)
        got=verify.restore(x[:,13:],c[:,13:],params)
        for k in ['variance','outside','mean','bipolar']:
            np.testing.assert_allclose(got['side_reason' if k=='bipolar' else k],
                                       expected[:,method.PLAN['arms'].index(k),13:],rtol=0,atol=1.e-12)
        np.testing.assert_allclose(transfer.lateral(x[:,13:],params),got['side_reason'],rtol=0,atol=1.e-12)
        np.testing.assert_array_equal(got['wrong_side'][:,method.PI[13:]-13],got['side_reason'])
        x[:,13:,0]+=1000
        np.testing.assert_allclose(transfer.lateral(x[:,13:],params),got['side_reason'],rtol=0,atol=1.e-12)
        params['bipolar']['coef'][13][0]=.05
        with self.assertRaises((RuntimeError,ValueError,AssertionError)):transfer.lateral(x[:,13:],params)


if __name__=='__main__':unittest.main()
