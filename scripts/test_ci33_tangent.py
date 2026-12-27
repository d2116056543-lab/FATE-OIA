import unittest
import numpy as np
import ci33_tangent as t
import ci33_bpe as bpe
from ci33_steer_verify import offset,b


class ConservationFit(unittest.TestCase):
    def setUp(self):
        gen=np.random.default_rng(12125);n=82
        self.v=gen.normal(size=(n,2,25));self.x=gen.uniform(0.,.25,(n,12,2))
        self.y=gen.random((n,25))<.3
        self.w=np.eye(4)[b.OWNER].T*gen.uniform(.03,.3,21)*np.where(np.arange(21)<15,1.,-1.)
        self.pi=gen.uniform(.1,.6,25)

    def test_joint_jacobian_matches_real_decoder(self):
        d=np.random.default_rng(199).normal(size=(len(self.v),12));eps=2.e-5
        spec=dict(edges=self.w,prior=self.pi);f=lambda a:offset(self.v,spec,a)
        numeric=(f(eps*d)-f(-eps*d))/(2*eps)
        jac=t.tangent(self.v,self.w)
        np.testing.assert_allclose((jac@d.reshape(-1,4,3,1)).reshape(-1,12),numeric,rtol=2.e-7,atol=1.e-9)

    def test_direct_matches_frozen_fit_and_chunking(self):
        v,x,w,pi,y=self.v,self.x,self.w,self.pi,self.y
        rng=np.random.default_rng(1234);obs=rng.uniform(0.,.25,(len(y),25,4));obs[:,13:,1::2]=x;obs[:,4:,::2]=0.
        score=t.dec.signed_readout(v[:,0],v[:,1],w,pi);old=bpe.Fit();old.add(dict(bipolar=obs),score,y)
        ref=old.solve()['bipolar'];a=t.stats(v,x,w,pi,y);mean,coef=t.solve(a,False)
        for key,out in [('mean',mean),('coef',coef)]:
            np.testing.assert_allclose(out,np.array(ref[key])[13:,1::2],rtol=1.e-12,atol=1.e-12)
        chunks=sum(t.stats(v[i],x[i],w,pi,y[i]) for i in np.array_split(np.arange(len(y)),4))
        np.testing.assert_allclose(chunks,a,rtol=1.e-12,atol=1.e-12)
        params=t.solve(chunks,True);change=t.proposed(x,params)
        self.assertLessEqual(abs(change).max(),1.5)
        np.testing.assert_array_equal(t.proposed(x[:,t.dec.PI[13:]-13],params),change[:,t.dec.PI[13:]-13])
        broken=a.copy();broken[1,0,0]=np.nan
        with self.assertRaises(ValueError):t.solve(broken,True)


if __name__=='__main__':unittest.main()
