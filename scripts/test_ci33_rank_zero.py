"""CPU regression tests for directional credit and group-zero likelihoods."""
import itertools
import unittest
import numpy as np
import torch
from ci33_dpr_check import compare_gradients
import ci33_zero as zero


class RankZeroTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(53133)
        torch.set_num_threads(2)

    def test_endpoint_assignment_and_degenerate_batches(self):
        for n in [1,6,30]:
            for share in (True,False):
                y=(torch.rand(n,25)>.7).float()
                y=torch.cat([y,y[:,zero.inc.dual.FLIP]])
                g=torch.arange(n).repeat(2)
                if share:g.zero_()
                vals=compare_gradients(torch.randn_like(y),torch.randn_like(y,requires_grad=True),y,g)
                if share or n==1:self.assertEqual(sum(vals.values()),0.)

    def test_all_eight_patterns(self):
        l=torch.randn(2,4,3,dtype=torch.float64,requires_grad=True)
        g=torch.randn(2,4,dtype=torch.float64);pi=g.sigmoid();q=l.sigmoid()
        patterns=torch.tensor(list(itertools.product([0.,1.],repeat=3))).to(l)[:,None,None,:]
        p=torch.stack([(-zero.likelihood(l,g,t.expand_as(l))).exp() for t in patterns])
        torch.testing.assert_close(p.sum(0),torch.ones_like(pi))
        torch.testing.assert_close((p[...,None]*patterns).sum(0),pi[...,None]*q)
        derivative=torch.autograd.grad(zero.likelihood(l,g,torch.zeros_like(l)).sum(),l)[0]
        s=(1-q).prod(-1)
        torch.testing.assert_close(derivative,q*(pi*s/(1-pi+pi*s))[...,None])

    def test_extreme_group_zero(self):
        z=torch.tensor([[-90.,90.,-90.],[90.,90.,90.]],requires_grad=True)
        g=torch.tensor([90.,-90.],requires_grad=True)
        loss=zero.likelihood(z,g,torch.zeros_like(z))
        grad=torch.autograd.grad(loss.sum(),(z,g))
        self.assertTrue(torch.isfinite(loss).all() and all(torch.isfinite(v).all() for v in grad))

    def test_equal_initial_marginals_and_view_mapping(self):
        self.assertEqual([v-13 for v in zero.inc.dual.FLIP[13:]],zero.FLIP)
        r=(np.random.default_rng(8).uniform(size=(120,12))<.2).astype(int)
        net=zero.Probes(r);hr=torch.randn(20,12,128);avg=torch.randn(20,128)
        p=net(hr,avg);torch.testing.assert_close(p[:,0],p[:,6]);torch.testing.assert_close(p[:,5],p[:,6])
        losses=net(hr,avg,torch.tensor(r[:20],dtype=torch.float32))
        torch.testing.assert_close(losses[0],losses[2]);torch.testing.assert_close(losses[0],losses[3])
        losses.sum().backward()
        self.assertTrue(all(torch.isfinite(t.grad).all() for t in net.parameters()))


if __name__=='__main__':unittest.main()
