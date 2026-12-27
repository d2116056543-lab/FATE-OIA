import unittest
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
import ci28_demand as demand
import ci28_exchange as exchange
from ci28_fcrd import polarities
from ci33_witness import Witness
from ci33_mass import project
from ci33_pivot_rgb import pivots, decompose
from ci33_pivot_verify import STATES, tilt, marginal
from ci33_target_gap import gap
import ci33_orbit as core
import ci33_orbit_trial as tr


class OrbitTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(72);torch.set_num_threads(2)

    def test_exact_threshold_and_unequal_class_denominators(self):
        y=np.array([[1,1],[1,0],[0,0],[0,0]],bool);d=np.array([[1,0],[0,1],[1,0],[0,0]],bool)
        self.assertEqual(gap(y,d,.25+1.e-16)['min_swaps'],0)
        self.assertEqual(gap(y,d,.74)['min_swaps'],1)
        self.assertEqual(gap(y,d,.76)['min_swaps'],2)
        self.assertIsNone(gap(y,np.zeros_like(d),.76)['min_swaps'])

    def test_shift_preserves_full_longitudinal_joint(self):
        rng=np.random.default_rng(1);en=rng.normal(size=(59,2,16));diff=rng.normal(size=(59,2,2))
        out=tilt(en,diff);torch_shift=torch.tensor(diff.reshape(-1,2),requires_grad=True)
        t=core.conditional(torch.tensor(en.reshape(-1,16)),torch_shift,torch.tensor(STATES,dtype=torch.double))
        np.testing.assert_allclose(t.detach().numpy().reshape(en.shape),out,atol=2.e-15,rtol=0)
        np.testing.assert_allclose(marginal(out)[:,:,:2],marginal(en)[:,:,:2],atol=2.e-15,rtol=0)
        self.assertGreater(abs(marginal(out)-marginal(en)).max(),.5)
        grad=torch.autograd.grad(t.reshape(-1,4,4).logsumexp(1).sum(),torch_shift)[0]
        self.assertLess(float(abs(grad).max()),1.e-14)

    def test_conserve_per_polarity_and_zero_gradient_on_mass(self):
        r=torch.randn(17,12,dtype=torch.double);u=torch.randn_like(r,requires_grad=True)
        w=torch.rand(12,dtype=torch.double)+.03;z=core.conserve(r,u,w)
        edges=np.zeros((4,21));edges[2,9:12]=1.;edges[3,12:15]=1.
        edges[2,15:18]=-1.;edges[3,18:21]=-1.;edges[:,9:]*=w.numpy()
        np.testing.assert_allclose(z.detach().numpy(),project(r.numpy(),(r+u).detach().numpy(),edges),atol=2.e-14,rtol=0)
        def mass(q):return (torch.nn.functional.softplus(q)*w).reshape(-1,4,3).sum(-1)
        torch.testing.assert_close(mass(z),mass(r),atol=2.e-14,rtol=0)
        self.assertLess(float(abs(torch.autograd.grad(mass(z).sum(),u)[0]).max()),1.e-14)

    def test_exclude_same_prefix_and_mirror(self):
        z=torch.zeros(4,2,requires_grad=True);y=torch.tensor([[0,0],[1,0],[1,1],[0,0]])
        g=torch.tensor([1,1,2,3]);owner=torch.tensor([[0,1],[0,1],[1,1],[0,0]])
        loss,pairs=core.cross_rank(z,y,g,owner);self.assertEqual(pairs.tolist(),[1,2]);loss.backward()
        self.assertEqual(float(z.grad[2,0]),0.);self.assertLess(float(z.grad[2,1]),0.)
        self.assertEqual(float(core.cross_rank(z,y,g*0,owner)[0]),0.)

    def test_tangent_and_zero_change(self):
        a=torch.randn(2,128,dtype=torch.double);x=torch.randn(3,2,128,dtype=torch.double)
        b,t,r=decompose(a,x)
        torch.testing.assert_close((a+x)-(a+x).mean(-1,keepdim=True),b*(1+r)+t)
        self.assertLess(float(abs((b*t).sum(-1)).max()),2.e-14)
        self.assertLess(float(abs(t.mean(-1)).max()),1.e-14)
        s=dict(change=t,q=torch.cat([a.expand(3,-1,-1),a+x],1),q0=a.repeat(2,1).expand(3,-1,-1))
        s['live']=core.norm(s['q']);param=torch.zeros(2,2,128,dtype=torch.double)
        for arm in core.ACT:torch.testing.assert_close(core.address(s,param,arm),s['live'],rtol=0,atol=0)

    def test_frozen_and_active_paths(self):
        f=demand.Field(exchange.Field(torch.full((25,),.25),torch.ones(16)/16,polarities()))
        net=nn.ModuleDict(dict(field=f,detail=Witness())).requires_grad_(False)
        p=SimpleNamespace(net=net,mod=SimpleNamespace(addon=demand,exchange=exchange))
        pars=[torch.zeros(12,2,dtype=torch.double),torch.ones(12,2,dtype=torch.double)]
        s=core.context(p,torch.randn(8,144,25,1152),pars);nets,opt=tr.build('cpu')
        before=tr.observe(p,s,nets);self.assertEqual(abs(before['orbit_shift']).max(),0.)
        self.assertEqual(abs(before['orbit_update']).max(),0.)
        alt,r=pivots(net['detail'],s)
        for q in alt.values():torch.testing.assert_close(q[:,:2],s['live'][:,:2],rtol=0,atol=0)
        y=torch.randint(2,(4,25)).float();y[0]=1.;y[1]=0.
        y=torch.cat((y,y[:,core.PI.tolist()]))
        losses,pairs,grad=tr.step(p,s,nets,opt,y,torch.arange(4).repeat(2),1)
        self.assertGreater(grad['conditional'],0.)
        self.assertTrue(all(u.grad is None for u in net.parameters()))
        self.assertTrue(torch.equal(pairs['r_orbit'],pairs['r_opposite']))
        self.assertGreater(abs(tr.observe(p,s,nets)['orbit_update']).max(),0.)


if __name__=='__main__':unittest.main()
