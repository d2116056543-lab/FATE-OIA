import unittest
import numpy as np
import torch
import ci29_transport as tr


class Contract(unittest.TestCase):
    def test_permutation(self):
        group=np.repeat(np.arange(60),2)
        f=tr.split(group)
        y=np.tile(np.arange(120)[:,None]%2,(1,25))
        v=np.tile(np.arange(120)[:,None],(1,25))
        p,same=tr.exchange(v,y,group,f)
        self.assertEqual(same,0)
        self.assertTrue((f[p]==f[:,None]).all() and (group[p]!=group[:,None]).all())
        self.assertTrue((p%2==y).all())
        self.assertTrue((f[::2]==f[1::2]).all())

    def test_fold_held_solution(self):
        torch.manual_seed(30)
        x=torch.randn(100,17,dtype=torch.float64);y=torch.randn(100,100,dtype=torch.float64)
        f=torch.arange(len(x))%5
        m=tr.Moments(17,'cpu')
        for i in range(0,len(x),9):
            s=slice(i,i+9);m.add(x[s],f[s],y[s])
        w=m.solve();out=tr.apply(x,f,w)
        for k in range(5):
            a=x[f!=k];b=y[f!=k];mu=a.mean(0);sd=a.std(0,unbiased=False)
            u=(a-mu)/sd
            fit=torch.linalg.solve(u.T@u+len(u)*torch.eye(17),u.T@(b-b.mean(0)))
            torch.testing.assert_close(out[f==k],b.mean(0)+((x[f==k]-mu)/sd)@fit,rtol=1.e-10,atol=1.e-10)
        m.target[2]+=1234.
        self.assertTrue(torch.equal(w[2],m.solve()[2]))


if __name__=='__main__':
    unittest.main()
