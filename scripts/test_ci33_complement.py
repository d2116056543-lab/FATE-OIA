"""Invariant checks for rank transfers, fixed-support tilts and partial residuals."""
import unittest
import numpy as np
import torch
from ci33_comoment import covariance, SIDE, FLIP
from ci33_zero_rank_verify import fixed_margin, transfer, dec
from ci33_vspace import basis, block, controls, PartialFit, apply, PLAN
from ci33_vspace_verify import permute


class ComplementTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2205); torch.set_num_threads(2)

    def test_margins(self):
        x=np.array([[0.,2.],[1.,1.],[1.,4.],[2.,3.]])
        t=np.array([[9.,0.],[6.,-2.],[7.,5.],[8.,3.]])
        y=fixed_margin(x,t)
        np.testing.assert_array_equal(y,[[6.,0.],[8.,-2.],[7.,5.],[9.,3.]])
        np.testing.assert_allclose(transfer(x,x,t),[[6.,0.],[7.5,-2.],[7.5,5.],[9.,3.]])
        np.testing.assert_array_equal(np.asarray(SIDE)[FLIP],dec.PI[SIDE])

    def test_tilt(self):
        score=torch.randn(3,4,11,dtype=torch.double); score[:,:,7:]=-torch.inf
        vote=torch.randn_like(score);value=torch.randn(3,11,9,dtype=torch.double)
        def mean(t):return torch.softmax(score+t*vote,-1)@value
        result=covariance(score.softmax(-1),vote,value)
        torch.testing.assert_close(result,(mean(1.e-5)-mean(-1.e-5))/2.e-5,atol=1.e-8,rtol=1.e-7)
        torch.testing.assert_close(result,covariance(score.softmax(-1),vote+7.,value-4.))
        value[:,7:]=1.e6
        torch.testing.assert_close(result,covariance(score.softmax(-1),vote,value))

    def test_basis(self):
        kv=torch.randn(256,1152,dtype=torch.double);q,errors=basis(kv)
        self.assertLess(max(errors.values()),1.e-10)
        x=torch.randn(2,1152,dtype=torch.double)
        part=block(x@q,'beyond_v')@q[:,128:].T
        self.assertLess(float((part@kv[128:].T).abs().max()),1.e-9)
        self.assertGreater(float((part@kv[:128].T).abs().max()),1.)
        torch.testing.assert_close(part+block(x@q,'value')@q[:,:128].T,x)

    def test_partial_fit(self):
        n=90; z=torch.randn(n,25,dtype=torch.double);x=torch.randn(n,1,1152,dtype=torch.double)
        o=z[:,:1]; y=torch.randint(0,2,(n,1));fit=PartialFit()
        for ids in (slice(35),slice(35,None)):fit.add(x[ids],z[ids],o[ids],y[ids])
        w=fit.solve();d=apply(x,z,w);p=o.sigmoid();h=p*(1-p);u=controls(z)
        self.assertEqual(d.shape,(n,5,3,1));self.assertTrue(d.isfinite().all())
        check=(u.T@(h*d[:,:,:,0].reshape(n,-1))).abs().max()
        self.assertLess(float(check),1.e-7)
        # Direct weighted regression must agree with the blockwise Schur solve.
        design=torch.cat([u,x[:,0,:128]],1)
        r=design.T@(h*design);rhs=design.T@(y-p)
        r[:26,:26]+=torch.eye(26,dtype=r.dtype)*1.e-8
        residual=r[26:,26:]-r[26:,:26]@torch.linalg.solve(r[:26,:26],r[:26,26:])
        r[26:,26:]+=torch.eye(128,dtype=r.dtype)*residual.trace()/n/PLAN['rms'][1]**2
        old_only=u@torch.linalg.solve(r[:26,:26],rhs[:26])
        torch.testing.assert_close(design@torch.linalg.solve(r,rhs)-old_only,d[:,0,1],rtol=1.e-7,atol=1.e-9)

    def test_shuffle(self):
        rng=np.random.default_rng(27); x=rng.normal(size=(1000,8));g=np.arange(1000)//2
        d=np.broadcast_to(np.arange(len(g))[:,None],x.shape)
        out=permute(x,d,g,335)
        self.assertFalse((g[out]==g[:,None]).any())
        for j in range(8):
            bins=np.argsort(np.argsort(x[:,j]))//50
            np.testing.assert_array_equal(bins,bins[out[:,j]])


if __name__=='__main__':unittest.main()
