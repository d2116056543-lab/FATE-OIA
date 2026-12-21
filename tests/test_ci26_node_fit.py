import unittest
import numpy as np

from fate_oia.engine.ci26_node_fit import learn, partition


class TestNodeFit(unittest.TestCase):
    def test_unused_sources_only(self):
        names = ['a_0.jpg','a_4.jpg','b_0.jpg','c_0.jpg','d_0.jpg','e_1.jpg']
        split = dict(proposal=[0,1,2],approval=[3],route=[4],C=[5])
        assigned = dict(proposal=[names[0]],approval=[],route=[],C=[names[5]])
        self.assertEqual(partition(names,split,assigned),dict(proposal=[2],approval=[3],route=[4]))
        with self.assertRaises(ValueError):
            partition(names,dict(split,approval=[2,3]),assigned)
        with self.assertRaises(ValueError):
            partition(names,split,dict(assigned,route=[names[3]]))

    def test_positive_reverse_and_insufficient_support(self):
        rng = np.random.default_rng(85)
        fold = np.arange(500)%5
        m = rng.normal(size=(500,4))*.2
        y = (rng.normal(size=m.shape)+m>0).astype(float)
        y[:,2:] = 0
        y[0,2] = 1
        y[::5,3] = 1
        v = y*2.-1.+rng.normal(size=y.shape)*.01
        v[:,1] *= -1.
        w,data = learn(m[...,None],v,m,y,fold)
        self.assertEqual(w['gate'].tolist(),[True,False,False,False])
        self.assertEqual(data['supported'],[True,True,False,False])
        self.assertTrue(np.isfinite(w['context']).all())
        with self.assertRaises(ValueError):
            learn(m[...,None],v,m,y,fold%3)
