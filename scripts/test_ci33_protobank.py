import unittest
import numpy as np
import torch
from torch.nn import functional as F
import ci33_protobank as b
import ci33_proto_rgb as rgb
import ci33_proto_screen as probe


class TestBank(unittest.TestCase):
    def test_boost_preserves_ratios_and_sham_norm(self):
        t=torch.rand(20,21,generator=self.gen);t[0]=0.;t[1]=1.;t[2:5]*=.001
        roles=torch.randn(20,21,128,generator=self.gen)
        boost,swap,neg,mass=rgb.paths.moves(t,roles)
        torch.testing.assert_close(boost.norm(dim=-1),swap.norm(dim=-1))
        self.assertTrue((boost[:2]==0).all());self.assertTrue((mass[2:5]<.05).all())
        before=-neg;after=before+boost
        torch.testing.assert_close(after[2:5]*mass[2:5].sqrt()[...,None],before[2:5])

    def setUp(self):
        self.rng=np.random.default_rng(3381);self.gen=torch.Generator().manual_seed(3381)
        self.y=self.rng.random((300,25))>.6;self.g=np.repeat(np.arange(150),2)

    def bank(self):
        q=b.Bank(self.y,self.g,'cpu')
        for i in range(0,300,30):
            q.add(np.arange(i,i+30),dict(hr=torch.randn(60,21,128,generator=self.gen),
                                         aux=dict(h=torch.randn(60,4,128,generator=self.gen))))
        return q,q.finish()

    def test_no_prefix_leak(self):
        q,v=self.bank();self.assertTrue((q.fold==q.fold[q.rand]).all())
        self.assertTrue((self.g[q.rand]!=self.g).all()); self.assertTrue((q.rand[1::2]==1+q.rand[::2]).all())
        for i in range(6):
            keep=q.fold!=i;self.assertEqual(v['an'][i,0,0].sum(),2*int(keep.sum()))
            self.assertEqual(v['rn'][i,0,3].sum(),2*int(self.y[keep,7].sum()))
            self.assertEqual(v['rn'][i,1,3].sum(),2*int((~self.y[keep,7]&~self.y[keep,1]).sum()))
            self.assertEqual(v['rn'][i,1,15].sum(),2*sum(int((~self.y[keep,k]&self.y[keep,j]).sum()) for j,k in [(2,19),(3,22)]))
        i=q.fold[0];r=b.Bank(self.y,self.g,'cpu');ix=np.flatnonzero(q.fold==i)
        r.add(ix,dict(hr=torch.ones(2*len(ix),21,128),aux=dict(h=torch.ones(2*len(ix),4,128))))
        self.assertEqual(r.state['rn'][i].sum(),0);self.assertEqual(r.state['an'][i].sum(),0)

    def test_cosine_reference(self):
        q,s=self.bank();h=torch.randn(4,4,128,generator=self.gen);x=torch.randn(4,21,48,128,generator=self.gen)
        w=torch.rand(4,21,48,generator=self.gen).softmax(-1);hr=(x*w[...,None]).sum(-2)
        psi,alpha=rgb.read_prototypes(s,h,hr,x,x,w)
        torch.testing.assert_close(psi[:,:,0],psi[:,:,3]);self.assertEqual(psi.shape,(4,6,5,21))
        torch.testing.assert_close(alpha.sum(-1),torch.ones(4,6,4,dtype=torch.double))
        for j in (2,5,17):
            a=F.normalize(x[2,j].double(),dim=1)
            def stat(k):
                prot=F.normalize(s['r'][1,k,j].double(),dim=1)[:s['limit'][1,j]]
                return (8*(a@prot.T)).logsumexp(1)/8
            val=stat(0)-stat(1);expected=(val*w[2,j]).sum()/w[2,j].double().sum()
            self.assertAlmostEqual(psi[2,1,0,j].item(),expected.item(),places=6)

    def test_no_pretend_negative_certainty(self):
        y=torch.zeros(3,25,dtype=torch.bool);y[1,:4]=True;y[2,4:]=True
        r=b.membership(y,y)
        self.assertTrue(r[0,1,:15].all() and not r[0,1,15:].any())
        self.assertTrue(r[1,1,15:].all() and not r[1,1,:15].any())
        self.assertFalse(r[2,1].any());self.assertTrue(r[2,0].all())

    def test_frozen_probe_no_label_access(self):
        x=self.rng.normal(size=(300,21));a=self.rng.random((300,4,4));a/=a.sum(2,keepdims=True)
        z=self.rng.normal(size=(300,25));test=self.g%5==1
        a1,p1=probe.ridge(x,a,z,self.y,test);self.y[test]=~self.y[test]
        a2,p2=probe.ridge(x,a,z,self.y,test);self.assertEqual(p1,p2);np.testing.assert_array_equal(a1,a2)
        self.assertTrue(abs(a1).max()<=.5);self.assertEqual(a1.shape,(60,25))

    def test_six_group_masses(self):
        x=self.rng.normal(size=(300,21));d=self.rng.normal(size=x.shape);w=self.rng.random(21)+.01
        z,err=probe.conserve(x,d,w);self.assertLess(err,1.e-12)
        for i,j in probe.GROUPS:
            def mass(t):return np.logaddexp(0.,t[:,i:j])@w[i:j]
            np.testing.assert_allclose(mass(z),mass(x),atol=2e-12,rtol=0)
        np.testing.assert_allclose(probe.conserve(x,x*0,w)[0],x,atol=2e-12,rtol=0)


if __name__=='__main__':unittest.main()
