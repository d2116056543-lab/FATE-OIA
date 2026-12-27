import unittest
from unittest.mock import patch

import numpy as np
import torch

import ci33_sbef_verify as verify
from ci33_sbef_rgb import shuffle, summarize


class PredicateFieldTests(unittest.TestCase):
    def test_matched_cell_shuffle(self):
        gen=torch.Generator().manual_seed(11)
        x=torch.randn(2,21,3600,generator=gen)
        v=shuffle(x,gen)
        self.assertFalse((x==v).any())
        def sorted_cells(t):return t.unflatten(-1,(144,25)).sort(-1).values
        torch.testing.assert_close(sorted_cells(x),sorted_cells(v),rtol=0,atol=0)
        aa=torch.rand(2,4,3600,generator=gen).softmax(-1)
        a=summarize(x,aa,'signed');b=summarize(x,aa,'noprod')
        self.assertEqual(a.shape,(2,4,10))
        self.assertTrue((a[...,[4,9]]>0).all());self.assertFalse(b[...,[4,9]].any())
        a[...,[4,9]]=0.;torch.testing.assert_close(a,b,rtol=0,atol=0)

    def test_frozen_intercept_and_sham(self):
        g=np.repeat(np.arange(30),2);x=np.c_[np.arange(len(g)),g]
        buckets=np.repeat(np.arange(3),20)
        v,n=verify.placebo(x,buckets,g,102)
        self.assertEqual(n,len(g));self.assertTrue((v[:,1]!=g).all())
        np.testing.assert_array_equal(buckets[v[:,0]],buckets)
        np.testing.assert_array_equal(np.sort(v[:,0]),x[:,0])
        p=verify.ridge(np.c_[np.ones(len(x)),x],np.full(len(x),.2))
        np.testing.assert_allclose(p,[.2,0.,0.],atol=1.e-10)

    def test_outer_answers_never_enter_the_probe(self):
        rng=np.random.default_rng(12)
        def row(n):
            z=rng.normal(size=(n,25))
            return dict(y=rng.random((n,25))<.35,live=z,group=np.arange(n),spec={},
                        z={'static':z+.25*rng.normal(size=z.shape)},
                        views={'live':np.stack((z,z[:,verify.dec.PI]),1)},
                        fields={k:rng.normal(size=(n,4,10)) for k in verify.FIELDS})
        c,r=row(220),row(260)
        def simple(a,b,s):return .75*a+.25*b[:,verify.dec.PI]
        with patch.object(verify.axis,'read',side_effect=simple):
            x,u=verify.fit(c,r);r['y']=~r['y'];z,v=verify.fit(c,r)
        self.assertEqual(u,v)
        for k in x:np.testing.assert_array_equal(x[k],z[k])

    def test_opposite_label_matching(self):
        y=np.array([True,False,False,True,False]);m=np.repeat(y[:,None],25,1)
        z=np.full(m.shape,1.);r=dict(y=m,live=z,z={'static':z.copy()},tau=np.full(25,.5),group=np.array([1,1,2,3,4]))
        r['z']['static'][-1,0]=-1
        rows=verify.concordance(r,r,dict(truth=m.astype(float),flat=z))
        self.assertEqual(rows[0]['pairs']['all'],3)
        self.assertEqual(rows[1]['pairs']['all'],5)
        self.assertEqual(rows[0]['ranking']['all'],dict(truth=1.,flat=.5))


if __name__=='__main__':unittest.main()
