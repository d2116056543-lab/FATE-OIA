import unittest
import numpy as np
import torch
import ci33_claim as c
import ci33_claim_screen as screen


class TestClaim(unittest.TestCase):
    def test_crossfit_label_isolation(self):
        g=np.repeat(np.arange(45),2);f,pairs=screen.folds(g)
        np.testing.assert_array_equal(f[::2],f[1::2]);self.assertEqual(pairs.shape,(2,90))
        gen=np.random.default_rng(34);x=gen.normal(size=(90,2,3));z=gen.normal(size=(90,2));y=z>0
        q=screen.crossfit(x,z,y,f,[1,0]);y[f==2]=~y[f==2]
        r=screen.crossfit(x,z,y,f,[1,0]);np.testing.assert_array_equal(q[f==2],r[f==2])
        self.assertTrue(np.max(abs(q-r))>0)

    def test_ties_and_source_exclusion(self):
        g=np.array([0,1,1,2,2,2,3]); y=np.array([1,1,0,1,1,0,0],bool);s=np.array([1,2,3,1,1,2,1])
        _,p=screen.folds(g);ap,auc=screen.pair_ap(y,s,p)
        num=np.mean([float(s[i]>s[j])+.5*(s[i]==s[j]) for i in np.where(y)[0] for j in np.where(~y)[0] if g[i]!=g[j]])
        self.assertAlmostEqual(auc,num);self.assertAlmostEqual(ap,(1/3+3*4/7)/4)

    def test_conditional_variance(self):
        gen=np.random.default_rng(36);x=gen.normal(size=(500,2,4));z=gen.normal(size=(500,2))
        a=np.stack((2*x[:,:,1]+z,gen.normal(size=z.shape),z*0),-1);res=screen.residual(a,z,x)
        self.assertTrue((res[:,0]<1e-15).all() and (res[:,1]>.90).all() and (res[:,2]==0).all())

    def test_owner_and_sham(self):
        a, x = c.masks(False, 'cpu'); b, y = c.masks(True, 'cpu')
        self.assertEqual(x.tolist(), c.OWNER)
        self.assertEqual(sorted(c.SHUFFLE), list(range(21)))
        self.assertTrue((x != y).all())
        self.assertTrue(torch.equal(x.bincount(),y.bincount()))
        self.assertTrue(torch.equal(a.sum(1),b.sum(1)))

    def test_disjoint_and_shared(self):
        w = torch.zeros(1,4,25,dtype=torch.double); v = torch.zeros(1,21,25,dtype=torch.double)
        ix = torch.arange(4).reshape(1,4,1); jx = torch.arange(4,25).reshape(1,21,1)
        w.scatter_(2,ix,1.); v.scatter_(2,jx,1.)
        a,r=c.claims(w,v,ix,jx)
        self.assertEqual(a.abs().sum(),0); self.assertTrue(r[...,0].eq(1.).all());self.assertEqual(r[...,1:].sum(),0)
        w.fill_(0.);v.fill_(0.);ix.zero_();jx.zero_();w.scatter_(2,ix,1.);v.scatter_(2,jx,1.)
        a,r=c.claims(w,v,ix,jx)
        torch.testing.assert_close(a,torch.full_like(a,1/3))
        torch.testing.assert_close(r[0,3,0],torch.tensor([1/21,5/21,.5],dtype=r.dtype))

    def test_mass_protected_and_score_order(self):
        w=torch.tensor([[[.65,.23,.12]]],dtype=torch.double);t=w.new_tensor([[[2.,-1.,3.]]])
        g=w.new_tensor([[[[1.,0.],[0.,1.],[0.,0.]]]])
        m=c.measure(w,t,g);u=c.measure(w,t,g,torch.tensor([[[1,2,0]]]))
        self.assertTrue(torch.equal(m[...,:2],u[...,:2]));self.assertFalse(torch.equal(m,u))
        self.assertGreater(float(u[...,2:].abs().max()),.01)
        torch.testing.assert_close(c.measure(w,t+4.,g),m)
        self.assertAlmostEqual(float(c.measure(w,t,torch.ones_like(g))[...,2:].abs().max()),0.)
        self.assertAlmostEqual(float(c.measure(w,t*0+2,g)[...,2:].abs().max()),0.)

    def test_independent_dense_reference(self):
        gen=torch.Generator().manual_seed(71)
        def random(k,n):
            x=torch.rand(2,k,15,dtype=torch.double,generator=gen);v,i=x.topk(n,-1)
            return torch.zeros_like(x).scatter(2,i,v.softmax(-1)),i
        aa,ia=random(4,7);ar,ir=random(21,4);a,r=c.claims(aa,ar,ia,ir)
        for j,(ss,oo) in enumerate(zip(c.SUPPORT,c.CONTRAST)):
            s=ar[:,slice(*c.GROUPS[ss])].mean(1);o=ar[:,slice(*c.GROUPS[oo])].mean(1)
            for k,val in enumerate((s,o)):
                z=val/(s+o+aa[:,j]).clamp_min(1e-15)
                torch.testing.assert_close(z.gather(1,ia[:,j]),a[:,j,:,k])
        for j,owner in enumerate(c.OWNER):
            start,stop=next((l,h) for l,h in c.GROUPS if l<=j<h)
            sib=ar[:,[i for i in range(start,stop) if i!=j]].sum(1)
            total=ar.sum(1).clamp_min(1e-15);act=aa[:,owner]
            for k,val in enumerate((ar[:,j]/total,sib/total,act/(act+ar[:,j]).clamp_min(1e-15))):
                torch.testing.assert_close(val.gather(1,ir[:,j]),r[:,j,:,k])


if __name__=='__main__':unittest.main()
