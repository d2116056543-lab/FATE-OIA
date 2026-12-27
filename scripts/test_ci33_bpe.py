import unittest
import numpy as np
import torch

import ci33_bpe as bpe
import ci33_bpe_verify as replay
import ci33_certificate as cert
from ci33_svtrain_attribution import shapley


class BPE(unittest.TestCase):
    def test_equal_patch_zero_and_sign_swap(self):
        weights=torch.tensor([.08,.17,.3,.45]);v=torch.full_like(weights,53.)
        stats=bpe.patch_stats(v,weights)
        np.testing.assert_allclose(stats,[53.,0.,0.,0.],rtol=0,atol=1.e-12)
        v[1]=-4.;s=bpe.patch_stats(v,weights);t=bpe.patch_stats(-v,weights)
        torch.testing.assert_close(s[1:],t[[2,1,3]])
        self.assertTrue((s[1:]>0).all())
        s2=bpe.patch_stats(v+4.,weights*2)
        torch.testing.assert_close(s[1:],s2[1:])

    def test_tails_are_not_necessarily_polarity(self):
        # Symmetric heterogeneous patches have equal positive and negative gaps.
        v=torch.tensor([-5.,0.,0.,5.]);w=torch.ones_like(v)
        s=bpe.patch_stats(v,w);self.assertAlmostEqual(float(s[1]),float(s[2]))
        self.assertGreater(float(s[1]),1.)

    def test_no_overlap(self):
        v=torch.arange(32).reshape(2,16,1).float();a=torch.zeros(2,3,16);a[:,:,:5]=.2
        w,inside,out=bpe.gather(v,a,5,torch.Generator().manual_seed(132))
        self.assertTrue(((inside%16)<5).all() and ((out%16)>=5).all())
        self.assertTrue((w>0).all());a[1,0,4]=0
        with self.assertRaises((RuntimeError,ValueError,AssertionError)):bpe.gather(v,a,5,torch.Generator())

    def test_independent_replay_and_ties(self):
        rng=np.random.default_rng(13);z=rng.standard_normal((123,25));y=rng.random(z.shape)<.4
        m,off=[rng.random((123,25,4)) for _ in range(2)]
        t=bpe.features(m,off,z);fit=bpe.Fit()
        for ids in np.array_split(np.arange(len(y)),8):fit.add({k:v[ids] for k,v in t.items()},z[ids],y[ids])
        pars=fit.solve();d=bpe.apply(t,pars)
        np.testing.assert_allclose(d,replay.reconstruct(m,off,z,pars),atol=1.e-12,rtol=0.)
        pars['bipolar']['coef'][2][0]+=1.
        with self.assertRaises((RuntimeError,ValueError,AssertionError)):replay.reconstruct(m,off,z,pars)

    def test_certificate_label_states(self):
        y=np.zeros((5,25),bool);y[:3,2]=True;y[[0,1,3],13]=True;y[[0,2,3,4],19]=True
        np.testing.assert_array_equal(cert.target(y)[:,0].argmax(1),[0,0,2,2,1])
        np.testing.assert_array_equal(cert.target(y).sum(2),np.ones((5,2)))
        x=np.random.default_rng(41).normal(size=(5,2,6));fit=cert.calibrate(x,cert.target(y))
        p=cert.posterior(x,fit);np.testing.assert_allclose(p.sum(2),np.ones((5,2)))
        np.testing.assert_allclose(cert.posterior(x[:,::-1],fit),p[:,::-1])

    def test_decomposition(self):
        rows={}
        for i in range(8):
            name=format(i,'03b');a,b,c=map(int,name)
            rows[name]={k:[5*a+2*b+3*c+6*a*b*c] for k in ['f1','each','by_label','equal_tp']}
        result=shapley(rows)
        np.testing.assert_allclose(list(result['f1'].values()),[[7],[4],[5]])


if __name__=='__main__':unittest.main()
