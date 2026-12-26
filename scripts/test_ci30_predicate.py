import hashlib
import unittest
import numpy as np

from ci30_predicate import PI, signed_readout, sigmoid, marginal
from ci30_verify import unpack_proof, verify_decisions


class ReceiptTest(unittest.TestCase):
    def setUp(self):
        self.names = np.array(['frame_a','frame_b'])
        self.sha = hashlib.sha256(self.names.tobytes()).hexdigest()
        self.p = np.linspace(0.,1.,50).reshape(2,25)
        self.tau = np.full(25,.5)
        self.packed = np.packbits(self.p >= self.tau,axis=1)

    def test_order(self):
        with self.assertRaisesRegex(ValueError,'Image order'):
            unpack_proof(self.names[::-1],self.sha,self.packed)

    def test_bit_error(self):
        verify_decisions(self.p,self.tau,unpack_proof(self.names,self.sha,self.packed))
        self.packed[0,3] ^= 128
        with self.assertRaisesRegex(ValueError,'Deployment decisions'):
            verify_decisions(self.p,self.tau,unpack_proof(self.names,self.sha,self.packed))

    def test_padding(self):
        self.packed[0,3] ^= 1
        with self.assertRaisesRegex(ValueError,'packing'):
            unpack_proof(self.names,self.sha,self.packed)


class SignedTest(unittest.TestCase):
    def setUp(self):
        self.w = np.zeros((4,21))
        self.w[0,:3] = self.w[1,3:9] = self.w[2,9:12] = self.w[3,12:15] = .25
        self.w[2,15:18] = self.w[3,18:] = -.25
        self.prior = np.full(25, .5)
        rng = np.random.default_rng(825)
        self.x, self.y = rng.normal(size=(2,30,25))

    def out(self, mode='signed'):
        return signed_readout(self.x,self.y,self.w,self.prior,mode=mode)

    def test_reflection(self):
        self.assertEqual(PI.tolist(), [0,1,3,2,4,5,6,7,8,9,10,11,12,16,17,18,13,14,15,22,23,24,19,20,21])
        np.testing.assert_array_equal(PI[PI],np.arange(25))

    def test_two_views(self):
        out = self.out('mirror_only')
        np.testing.assert_array_equal(out[:,:4], .75*self.x[:,:4]+.25*self.y[:,[0,1,3,2]])
        np.testing.assert_allclose(sigmoid(out[:,4:]),.75*sigmoid(self.x[:,4:])+.25*sigmoid(self.y[:,PI[4:]]),atol=1e-14)

    def test_parallel(self):
        result, base = self.out(), self.out('mirror_only')
        np.testing.assert_array_equal(result[:,:4],self.out('no_r')[:,:4])
        np.testing.assert_array_equal(result[:,4:],self.out('no_a')[:,4:])
        np.testing.assert_array_equal(self.out('no_r')[:,4:],base[:,4:])
        np.testing.assert_array_equal(self.out('no_a')[:,:4],base[:,:4])
        np.testing.assert_allclose(result[0],signed_readout(self.x[:1],self.y[:1],self.w,self.prior)[0],rtol=0,atol=1e-14)

    def test_silence_and_direction(self):
        self.x.fill(-500.); self.y.fill(-500.)
        self.x[:,:4] = self.y[:,:4] = 0.
        np.testing.assert_allclose(self.out()[:,:4],0.,atol=1.e-100)
        self.x[:,19] = self.y[:,22] = 2.
        np.testing.assert_allclose(self.out()[:,2],-.25*np.logaddexp(0.,2.))
        self.assertTrue(np.allclose(self.out()[:,3],0.))

    def test_own_unary_logit_not_saturated(self):
        states = (np.arange(16)[:,None] >> np.arange(4)) & 1
        e = self.x[:,:16]+states[:,2]*40.
        delta = marginal(e + states[:,2],states)-marginal(e,states)
        np.testing.assert_allclose(delta[:,2],1.,atol=1.e-12)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            self.out('invalid')
        self.x[0,3] = np.nan
        with self.assertRaises(ValueError):
            self.out()
        self.x.fill(0.)
        self.w[0,0] = 0.
        with self.assertRaises(ValueError):
            self.out()


if __name__ == '__main__':
    unittest.main()
