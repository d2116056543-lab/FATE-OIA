import unittest
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
import ci28_demand as demand
import ci28_exchange as exchange
from ci28_fcrd import polarities
import ci33_daw as daw
import ci33_daw_trial as trial
from ci33_cfs_trial import probe,single
from ci33_cfs_verify import difficult
from ci33_phase_replay_verify import compare
from ci33_count_verify import PRIMARY,partition_energy,effective_shift
from ci33_daw_verify import check_probe,ARMS
import ci30_predicate as decoder


class CounterfactualTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(291);torch.set_num_threads(2)

    def test_no_intercept_and_absent_class(self):
        y=torch.randint(2,(40,4)).double();y[:,0]=0;y[:,1]=1
        dz=torch.randn_like(y,requires_grad=True);z=torch.randn_like(y,requires_grad=True);cut=torch.zeros(4)
        w,ok=daw.balanced_weights(y,torch.rand_like(y));self.assertEqual(ok.tolist(),[False,False,True,True])
        torch.testing.assert_close((w*y).sum(0),.5*ok.double());torch.testing.assert_close((w*(1-y)).sum(0),.5*ok.double())
        def loss(q):return daw.gains(q,z,y,cut,'daw')[0]
        before=loss(dz);after=loss(dz+torch.tensor([1.,2.,30.,-27.]))
        torch.testing.assert_close(before,after,atol=1.e-13,rtol=0);before.backward()
        self.assertIsNone(z.grad);self.assertEqual(dz.grad[:,:2].abs().sum(),0.)
        self.assertLess(float(dz.grad.sum(0).abs().max()),1.e-13)
        self.assertGreater(float(dz.grad[:,2:].norm()),0.)
        self.assertEqual(float(daw.gains(dz,z,y*0,cut,'daw')[0]),0.)

    def test_marginal_identity_not_joint_replacement(self):
        states=torch.tensor([[i>>j&1 for j in range(4)] for i in range(16)],dtype=torch.double)
        en=torch.randn(41,16,dtype=torch.double);shift=torch.randn(41,4,dtype=torch.double)
        def marginal(u,x):return torch.stack([torch.logsumexp(u[:,s.bool()],1)-torch.logsumexp(u[:,~s.bool()],1) for s in x.T],1)
        alt=single(marginal,states,en,shift)
        torch.testing.assert_close(alt,marginal(en,states)+shift,atol=3.e-15,rtol=0)
        self.assertGreater(float((alt-marginal(en+shift@states.T,states)).abs().max()),.1)

    def test_gradients_and_factual_match(self):
        p=SimpleNamespace(mod=SimpleNamespace(addon=demand,exchange=exchange),daw_cut=torch.arange(4)*.1)
        f=demand.Field(exchange.Field(torch.full((25,),.25),torch.ones(16)/16,polarities()))
        h=nn.ModuleDict(dict(field=f,detail=daw.old.Witness()));raw=torch.randn(6,144,25,1152)
        y=torch.randint(2,(3,25)).float();y[0]=1;y[1]=0;y=torch.cat((y,y[:,daw.old.dual.FLIP]));g=torch.arange(3).repeat(2)
        base=daw.old.objective(p,h,raw,y,g,'paired',True,False)[0]
        for arm in daw.ARMS:
            h.zero_grad(set_to_none=True);loss,info,_=daw.objective(p,h,raw,y,g,arm,True,True)
            self.assertTrue(torch.isfinite(loss));loss.backward()
            if arm=='original':torch.testing.assert_close(base,loss,rtol=0,atol=0);continue
            self.assertGreater(loss,base);self.assertEqual(set(info['stat']),{'detail.aq'})
            self.assertEqual(len(info['gain']),5);self.assertEqual(info['valid'],2 if arm=='side' else 4)
        obs,error=probe(p,h,raw);self.assertLess(error,1.e-5)
        pars=[torch.zeros((12,2),dtype=torch.double),torch.ones((12,2),dtype=torch.double)]
        z=trial.observe(p,h,raw,pars);np.testing.assert_array_equal(z['single'],obs['static_single'])
        self.assertGreater(abs(obs['bare']-obs['static']).max(),0.)

    def test_pair_membership_from_reference(self):
        z=np.array([.02,.01,.025,.2,.8]);target=np.array([1,0,0,1,0],bool);group=np.array([0,0,1,2,3])
        v=difficult(z,z+target,target,0.,group);self.assertEqual(v['n'],1);self.assertEqual(v['delta'],1.)
        self.assertEqual(difficult(z+1,z,target,0.,group,reference=z)['n'],1)
        self.assertEqual(difficult(z+1,z,target,0.,group)['n'],0)

    def test_count_preserves_side_odds_and_does_not_force_exclusion(self):
        rng=np.random.default_rng(813);e=rng.normal(size=(30,2,16));dx=rng.normal(size=(30,2,4))
        st=np.asarray([[i>>j&1 for j in range(4)] for i in range(16)],float)
        def marginal(t):return decoder.marginal(t.reshape(-1,16),st).reshape(30,2,4)
        q=partition_energy(e,dx,st);z=q[PRIMARY]
        np.testing.assert_allclose(marginal(z)[:,:,2:],marginal(e)[:,:,2:],atol=1.e-13,rtol=0)
        np.testing.assert_allclose(partition_energy(e,dx*0,st)[PRIMARY],e,rtol=0,atol=1.e-13)
        self.assertTrue(np.isfinite(z).all());self.assertGreater(abs(marginal(z)[:,:,:2]-marginal(e)[:,:,:2]).max(),.01)
        actual,error=effective_shift(e,dx+.0003,st,marginal(e+dx@st.T))
        np.testing.assert_allclose(actual,dx,rtol=0,atol=1.e-11);self.assertGreater(error,0.)
        with self.assertRaises(AssertionError):partition_energy(e,dx,st[::-1])

    def test_no_warmup_leak(self):
        flags={k:dict(active=False) for k in ARMS};check_probe(flags,1)
        flags['daw']['active']=True
        with self.assertRaises((AssertionError,RuntimeError,ValueError)):check_probe(flags,1)

    def test_replay_rejects_changes(self):
        z=np.arange(75,dtype=float).reshape(3,25)/30-1.01;names=np.array(['a','b','c']);tau=np.full(25,.5)
        data=dict(z=z.copy(),bits=z>=0,names=names.copy());compare(names,z,tau,data)
        for key in data:
            corrupt={k:v.copy() for k,v in data.items()}
            if key=='names':corrupt[key]=names[::-1]
            elif key=='bits':corrupt[key][2,2]=False
            else:corrupt[key][0,0]+=1.e-6
            with self.assertRaises(AssertionError):compare(names,z,tau,corrupt)


if __name__=='__main__':unittest.main()
