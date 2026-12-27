import unittest

import numpy as np
import torch
import ci33_ctv_rgb as fit
import ci33_ctv_verify as verify


class TestCTV(unittest.TestCase):
    def setUp(self):
        # Windows oneMKL can reject valid batched LU pivots after a previous
        # suite changes its thread pool. Keep CPU reference tests isolated.
        self.addCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(1)
        torch.manual_seed(148)
        self.rng=np.random.default_rng(231)

    def test_masks_and_ties(self):
        m,own=fit.masks()
        self.assertEqual(m.sum(),63)
        np.testing.assert_array_equal(m.sum(2),[[6,12],[3,12],[9,6],[9,6]])
        np.testing.assert_array_equal(own,m.sum(1)==0)
        pi,side=fit.PI,fit.dec.SIDE
        edges={(j,k) for j,k in zip(*np.where(~own))}
        keys={min(e,(pi[e[0]],side[e[1]])) for e in edges}
        self.assertEqual(len(keys),36)

    def test_projected_donors_recreate_full_vectors(self):
        n=25
        v=torch.randn(n,2,25)
        hr=torch.randn(2*n,21,128)
        h=torch.randn(2*n,4,128);scene=torch.randn(2*n,128)
        z=torch.cat(v.unbind(1));x=fit.design(hr,z[:,4:],h,scene,z[:,:4])
        y=torch.randint(0,2,(n,4));offset=torch.randn(n,4)
        p=fit.Newton();p.add(x,y,offset);p.fit();obs=p.apply(x,hr)
        w,proj=verify.contributions(v.numpy(),obs['projection'].numpy())
        b=p.params['cross'][1].numpy()
        np.testing.assert_allclose(obs['cross'].numpy(),(w*proj).sum(2)+b,rtol=0,atol=1.e-10)
        # Hold recipient score gates fixed and switch visual vectors for both views.
        donor=np.roll(np.arange(n),3)
        alt=fit.design(hr[np.r_[donor,donor+n]],z[:,4:],h,scene,z[:,:4])
        swap=p.apply(alt,hr)['cross'].numpy()
        np.testing.assert_allclose(swap,(w*proj[donor]).sum(2)+b,rtol=0,atol=1.e-10)
        self.assertFalse(np.allclose(swap,obs['cross'].numpy()))
        for k in ['margin','scene','scores']:self.assertTrue(torch.equal(x[k],alt[k]))

    def test_newton_matches_dense_and_stream_order(self):
        n=120;x=torch.randn(n,4,7,dtype=torch.double)
        y=torch.randint(0,2,(n,4)).double();offset=torch.randn(n,4,dtype=torch.double)
        p=fit.Newton()
        for batch in torch.arange(n).split(17):p.add({'margin':x[batch]},y[batch],offset[batch])
        p.fit();w,b=p.params['margin']
        for j,cols in enumerate([[0],[1],[2,3],[2,3]]):
            t=x[:,cols].reshape(-1,7);a=offset[:,cols].flatten().sigmoid();r=y[:,cols].flatten()-a
            f=a*(1.-a);mu=f@t/f.sum();t=t-mu
            gram=t.T@(t*f[:,None]);penalty=.01*gram.trace()*torch.eye(7,dtype=t.dtype)
            expected=torch.linalg.solve(gram+penalty,t.T@r)
            torch.testing.assert_close(w[j],expected,rtol=0,atol=1.e-12)
            torch.testing.assert_close(b[j],-mu@expected,rtol=0,atol=1.e-12)

    def test_neutral(self):
        n=800;g=np.arange(n)//3;x=self.rng.normal(size=(n,4));p=self.rng.normal(size=(n,4,42))
        idx,details=verify.neutral(x,p,g)
        self.assertTrue(all(abs(r['cosine'])<=.03 for r in details))
        self.assertTrue((g[:,None]!=g[idx]).all())
        for j in range(4):
            for group in np.array_split(np.argsort(x[:,j]),8):self.assertEqual(set(idx[group,j]),set(group))
        np.testing.assert_array_equal(idx,verify.neutral(x,p,g)[0])
        with self.assertRaises((ValueError,RuntimeError,AssertionError)):verify.neutral(x,p,np.zeros(n))

    def test_never_count_only_repaired_errors(self):
        labels=np.zeros((10,25),bool);base=labels[:,:4].copy();base[:2,0]=1
        alt=base.copy();alt[:5,0]=~alt[:5,0]
        res=verify.effects(labels,base,base,base,alt)
        self.assertEqual([res['silent'][k] for k in ['fix','harm','net','fp_net']],[2,3,-1,-1])
        labels[0,4]=1
        res=verify.effects(labels,base,base,base,alt)
        self.assertEqual(res['silent']['net'],-2)
        self.assertEqual(res['marked']['net'],1)

    def test_replay_requires_reflection(self):
        v=self.rng.normal(size=(40,2,25));d=self.rng.normal(size=(40,4))
        from unittest.mock import patch
        with patch.object(verify.axis,'read',side_effect=lambda a,b,s:fit.dec.combine(a,b)):
            out=verify.replay(v,d,{})
        np.testing.assert_allclose(out-fit.dec.combine(v[:,0],v[:,1]),d.clip(-1.5,1.5),atol=1.e-13)


if __name__=='__main__':unittest.main()
