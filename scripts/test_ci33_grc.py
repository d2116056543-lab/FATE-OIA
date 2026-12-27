import unittest
from types import SimpleNamespace
import numpy as np
import torch
import ci33_grc as grc
from ci33_grc_trial import exchange


class GRC(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads,torch.get_num_threads());torch.set_num_threads(1)

    def test_rank_deficiency_and_commutation(self):
        rng=torch.Generator().manual_seed(42)
        g=torch.randn(3,5,16,dtype=torch.double,generator=rng);g[:,4]=g[:,1]
        x=torch.randn(3,12,16,dtype=torch.double,generator=rng)
        q,n=grc.basis(g);self.assertTrue((n==4).all())
        h=grc.remove(x,q);torch.testing.assert_close(h@g.transpose(1,2),torch.zeros(3,12,5,dtype=torch.double),atol=1.e-11,rtol=0)
        torch.testing.assert_close(grc.remove(h,q),h)
        w=torch.randn(3,6,12,dtype=torch.double,generator=rng).softmax(-1)-1./12
        torch.testing.assert_close(w@h,grc.remove(w@x,q))
        q2,_=grc.basis(-g.flip(1));torch.testing.assert_close(grc.remove(x,q2),h)

    def test_reflected_shuffle_and_full_grid(self):
        gen=torch.Generator().manual_seed(42);a,f=grc.permute_grid('cpu',gen)
        grid=torch.arange(3600).reshape(9,16,5,5).transpose(1,2).reshape(45,80)
        torch.testing.assert_close(a.sort().values,torch.arange(3600))
        back=torch.empty(3600,dtype=torch.long);back[grid]=grid.flip(1)
        torch.testing.assert_close(back[f[back]],a)
        raw=torch.randn(2,144,25,1152,generator=gen);g=torch.randn(2,3,5,384,generator=gen)
        def weights(n,k):
            w=torch.rand(2,n,3600,generator=gen);ix=w.topk(k).indices
            return torch.zeros_like(w).scatter(-1,ix,1./k)
        aux={'aa':weights(4,96),'ar':weights(21,48)}
        h=SimpleNamespace(kv=SimpleNamespace(weight=torch.randn(256,1152,generator=gen)))
        x,v,s,geo=grc.design(raw,g,aux,h,gen)
        self.assertEqual(tuple(geo.shape),(1,3,5));self.assertTrue((geo[...,4]==5).all())
        self.assertTrue(all(tuple(t.shape)==(1,25,128) for t in x.values()))
        torch.testing.assert_close(x['context'],grc.combine((v*s[:,:,None]).flatten(0,1)))
        self.assertFalse(torch.equal(x['misplaced'],x['context']))

    def test_stream_and_role_ties(self):
        gen=torch.Generator().manual_seed(43);x=torch.randn(39,25,8,dtype=torch.double,generator=gen)
        z=x[:,:,0];y=x[:,:,1].gt(0).double();one=grc.Fisher();two=grc.Fisher()
        one.add({'x':x},z,y)
        for i in (slice(15),slice(15,39)):two.add({'x':x[i]},z[i],y[i])
        for t,v in zip(one.solve()['x'],two.solve()['x']):
            torch.testing.assert_close(t,v);torch.testing.assert_close(t,t[grc.PI.tolist()],atol=0,rtol=0)

    def test_swapped_modulator_leaves_recipient_and_views_intact(self):
        rng=np.random.default_rng(49);n=440;g=np.arange(n)//2;z=rng.normal(size=(n,4))
        s=rng.normal(size=(n,2,8));c=rng.normal(size=(n,2,25,8));b=rng.normal(size=25)
        swapped,same,ix,diagnostic=exchange(g,z,s,c,b)
        self.assertTrue((g[ix]!=g[:,None]).all() and all(abs(u[0])<=.03 for u in diagnostic))
        np.testing.assert_allclose(same,np.einsum('nvkd,nvd->nk',c,s)+b)
        for j,k in [(0,0),(2,2),(13,2),(22,3)]:
            np.testing.assert_allclose(swapped[:,j],(s[ix[:,k]]*c[:,:,j]).sum((1,2))+b[j])
        with self.assertRaises(ValueError):grc.donor(z,np.zeros(n),s,44)


if __name__=='__main__':unittest.main()
