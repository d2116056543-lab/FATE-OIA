import unittest

import numpy as np

import ci32_rank as rank


class ConditionalRankTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        r = np.random.default_rng(3409)
        cls.q = r.random((1600, 2, 3, 3, 8))
        cls.z = r.normal(0, .2, size=(1600, 25))
        cls.y = r.random((1600, 25)) > .5
        cls.y[:, 2:4] = cls.q[:, :, :, 1, 1].mean(2) > .5
        cls.src = np.arange(len(cls.q)) // 3
        cls.tau = np.full(25, .5)
        cls.model = rank.fit(dict(aligned=cls.q[:1000], base=cls.z[:1000],
                                  group=cls.src[:1000], y=cls.y[:1000]), cls.tau)

    def test_pairs(self):
        m = self.z[:, 2:4]
        y = self.y[:, 2:4]
        a,b = rank.pairs(y,m,self.src)
        self.assertTrue((a%2 == b%2).all() and (self.src[a//2] != self.src[b//2]).all())
        self.assertTrue((y.ravel()[a] & ~y.ravel()[b]).all())
        self.assertLessEqual(abs(m.ravel()[a]-m.ravel()[b]).max(), .4)

    def test_protocol_and_independence(self):
        score = lambda kind: rank.predict(self.z,self.q,self.tau,self.model,kind)
        np.testing.assert_array_equal(score('off'), self.z)
        np.testing.assert_array_equal(score('action')[:,4:], self.z[:,4:])
        np.testing.assert_array_equal(score('reason')[:,:4], self.z[:,:4])
        z = score('joint')
        np.testing.assert_array_equal(z[:,4:19], self.z[:,4:19])
        np.testing.assert_allclose(rank.predict(self.z[:1],self.q[:1],self.tau,self.model),z[:1],atol=1.e-12)
        np.testing.assert_allclose(score('side_swap'),rank.predict(self.z,self.q[:,::-1],self.tau,self.model))
        self.assertLessEqual(abs(z-self.z).max(),.6)

    def test_recover_known_direction_out_of_sample(self):
        def evaluate(mode):
            v=rank.predict(self.z[1000:],self.q[1000:],self.tau,self.model,mode)[:,2:4]
            return np.mean((v>=0)==self.y[1000:,2:4])
        self.assertGreater(evaluate('joint'),evaluate('side_swap')+.15)

    def test_reject_nonfinite(self):
        q=self.q[:1].copy();q[0,0,0,1,0]=np.nan
        with self.assertRaises(ValueError): rank.predict(self.z[:1],q,self.tau,self.model)

    def test_same_source_only(self):
        with self.assertRaises(ValueError):
            rank.pairs(self.y[:,2:4],self.z[:,2:4],np.zeros_like(self.src))


if __name__=='__main__': unittest.main()
