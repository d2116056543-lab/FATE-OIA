import unittest
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
import ci28_demand as demand
import ci28_exchange as exchange
from ci28_fcrd import polarities
import ci33_jec as jec
from ci33_jec_verify import replay
from ci33_boundary_pairs import paired


class JointEnergyTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(30217)
        torch.set_num_threads(2)

    def test_prior_basis_and_interaction(self):
        prior=torch.tensor([.4,.6,.2,.3],dtype=torch.double)
        states=((torch.arange(16)[:,None]>>torch.arange(4))&1).double()
        p=(states*prior+(1-states)*(1-prior)).prod(1)
        b=jec.basis(states,prior)
        torch.testing.assert_close(p @ b,torch.zeros(6,dtype=p.dtype))
        torch.testing.assert_close((states.T*p) @ b,torch.zeros(4,6,dtype=p.dtype))
        for t,(i,j) in enumerate(jec.PAIRS):
            effect=b[(1<<i)+(1<<j)]-b[1<<i]-b[1<<j]+b[0]
            torch.testing.assert_close(effect,torch.eye(6,dtype=b.dtype)[t])

    def test_mirror_and_sham(self):
        e=torch.randn(10,4,128);w=torch.randn(4,128)*.05
        for sham in [True,False]:
            a=jec.coupling(e,w,sham)
            torch.testing.assert_close(a[:,[0,2,1,4,3,5]],jec.coupling(e[:,[0,1,3,2]],w,sham))
            self.assertTrue((a.abs()<=.5).all())
        self.assertTrue(all(i!=j for i,j in enumerate(jec.WRONG)))

    def test_projection(self):
        r=torch.randn(100,dtype=torch.double)
        for a in [r,-r,torch.zeros_like(r),torch.randn_like(r)]:
            c,stats=jec.protect(a,r)
            self.assertGreaterEqual(float((a+c)@r),-2.e-8)
            if a@r>=0:self.assertEqual(float(c.norm()),0.)
            self.assertTrue(torch.isfinite(stats).all())

    def test_audit_detects_broken_marginal_and_mean_view(self):
        prior=torch.tensor([.42,.44,.28,.33]);states=((torch.arange(16)[:,None]>>torch.arange(4))&1).float()
        u=torch.randn(3124,2,16);j=.5*torch.randn(3124,2,6).tanh()
        cal=.5*torch.randn(1312,2,6).tanh();cal[:,1]*=-.3;cal[:,1]+=.2
        basis=jec.basis(states,prior).T
        q=torch.zeros(3124,2,25);q[:,:,:4]=demand.marginal(u+j@basis,states)
        off=demand.marginal(u,states);mean=demand.marginal(u+cal.mean(0)@basis,states)
        inputs=[x.numpy() for x in (q,j,u,cal,states,prior,off,mean)]
        self.assertLess(max(replay(*inputs)['replay_max']),1.e-5)
        with self.assertRaises(AssertionError):replay(*inputs[:-1],inputs[-1][:,::-1])
        inputs[0][3123,1,3]+=.01
        with self.assertRaises(AssertionError):replay(*inputs)

    def test_prefix_pairs_ties_and_exclusions(self):
        truth=np.array([1,0,1,0,1],bool);g=np.array([0,0,1,2,4]);quiet=np.array([1,1,0,0,0],bool)
        s=dict(local=truth.astype(float),total=truth.astype(float),control=np.zeros(5))
        rows=paired(np.array([0.,0.,0.,0.,1.]),truth,g,quiet,s,0.,np.random.default_rng(441))
        self.assertEqual(rows['all']['pairs'],3);self.assertEqual(rows['all']['images'],4)
        self.assertEqual(rows['silent']['pairs'],0);self.assertEqual(rows['marked']['pairs'],1)
        self.assertEqual(rows['all']['concordance'],dict(local=1.,total=1.,control=.5))

    def test_assignment_and_stop_gradient(self):
        y=(torch.rand(60,25)<.12).float();y[:,:4]=(torch.rand(60,4)>.5).float()
        a=torch.randn(60,4,requires_grad=True); dep=torch.randn_like(a,requires_grad=True)
        v,m=jec.aligned(a,dep,y,'select');_,s=jec.aligned(a,dep,y,'permuted')
        self.assertTrue(torch.equal(m[:,2],~y[:,[13,14,15,19,20,21]].bool().any(1)))
        self.assertFalse(m[:,:2].any());self.assertFalse(torch.equal(m,s))
        for truth in [0,1]:
            valid=y[:,:4]==truth
            torch.testing.assert_close((m&valid).view(2,30,4).sum(1),(s&valid).view(2,30,4).sum(1))
        v.sum().backward();self.assertIsNone(dep.grad);self.assertTrue((a.grad==1).all())

    def test_parent_parity_and_training(self):
        p=SimpleNamespace(mod=SimpleNamespace(addon=demand,exchange=exchange))
        f=demand.Field(exchange.Field(torch.full((25,),.25),torch.ones(16)/16,polarities()))
        ref=nn.ModuleDict(dict(field=f,detail=jec.old.Witness()))
        nets=jec.build(ref);raw=torch.randn(4,144,25,1152)
        y=(torch.rand(2,25)<.25).float();y[0,2:4]=1.;y[1,2:4]=0.;y[0,13:]=0.
        # Real diagnostics require at least one same-action, opposite-reason cross-prefix pair.
        y[:,0]=1.;y[:,4]=torch.tensor([1.,0.])
        y=torch.cat((y,y[:,jec.dual.FLIP]));g=torch.arange(2).repeat(2)
        z=jec.old.predict(p.mod,ref,raw,'paired')[1]['z'].detach()
        for k,h in nets.items():
            with torch.no_grad():
                s=jec.routing.extract(p.mod,h,raw,False)
                self.assertTrue(torch.equal(jec.read(p.mod,h,s,k)[0]['z'],z))
            loss,info,ledger=jec.objective(p,h,raw,y,g,k,True,True)
            self.assertEqual(ledger.numel(),32);loss.backward()
            self.assertTrue(torch.isfinite(loss))
            if k not in ('original','project'):
                self.assertGreater(info['pair_grad'],0.)
                self.assertEqual(info['terminal'],0.)
            if k=='original':base=loss.detach()
            if k in ('pair','project'):torch.testing.assert_close(loss,base)
