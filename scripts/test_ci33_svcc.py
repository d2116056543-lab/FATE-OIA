import unittest
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
import ci28_demand as demand
import ci28_exchange as exchange
from ci28_fcrd import polarities
import ci33_svcc as study
import ci33_svcc_rgb as probe
import ci33_svcc_verify as verify
from ci33_pils_specificity import measure
from ci33_recheck_rgb import consensus, revise_query
from ci33_recheck_verify import validate_signal


class SVCC(unittest.TestCase):
    def test_sham_changes_every_sibling_set(self):
        for sl in (slice(0,15),slice(15,21)):
            a,b=[np.asarray(ids)[sl] for ids in (study.old.OWNER,study.SHAM)]
            np.testing.assert_array_equal(np.sort(a),np.sort(b))
            self.assertTrue(((a[:,None]==a)!=(b[:,None]==b)).any(1).all())

    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(33133)

    def test_donor_counts_polarity_prefix(self):
        gen=np.random.default_rng(799)
        for n in (9,89,1280):
            y=gen.random((n,25))<.25
            g=np.arange(n)//3
            t,info=study.donors(y,g)
            np.testing.assert_array_equal(y[:,:4],t[:,:4])
            for j in range(4):
                cols=4+np.flatnonzero(np.asarray(study.old.OWNER)==j)
                for ix in [cols[cols<19],cols[cols>=19]]:
                    np.testing.assert_array_equal(y[:,ix].sum(1),t[:,ix].sum(1))
                self.assertLessEqual(info[j]['changed'],info[j]['unconstrained_max'])
                audit=measure(y[:,cols]*1.,t[:,cols]*1.,y[:,j]*1)
                self.assertEqual(info[j]['changed'],audit['changed'])
            keep,info=study.donors(y,np.zeros(n))
            np.testing.assert_array_equal(keep,y)
        for n in range(2,48):
            x=gen.integers(0,4,n)
            ix,_=study.rotation(x,np.arange(n),gen)
            self.assertEqual((x!=x[ix]).sum(),min(n,2*(n-np.bincount(x).max())))

    def test_auxiliary_connectivity_and_no_inference_change(self):
        p=SimpleNamespace(mod=SimpleNamespace(addon=demand,exchange=exchange))
        field=demand.Field(exchange.Field(torch.full((25,),.25),torch.ones(16)/16,polarities()))
        ref=nn.ModuleDict(dict(field=field,detail=study.old.Witness()))
        nets=study.build(ref)
        x=torch.randn(6,144,25,1152)
        y=(torch.rand(3,25)<.34).float()
        y[:,0]=1.
        y[:,4:7]=torch.eye(3)
        y=torch.cat((y,y[:,study.old.dual.FLIP]))
        p.source_y=y.flip(0)
        g=torch.arange(3).repeat(2)
        with torch.no_grad():
            top=study.old.predict(p.mod,ref,x,'paired')[1]['z']
        for k,h in nets.items():
            with torch.no_grad():
                torch.testing.assert_close(study.old.predict(p.mod,h,x,'paired')[1]['z'],top,atol=0,rtol=0)
            val,stats,_=study.objective(p,h,x,y,g,k,True,True)
            self.assertTrue(torch.isfinite(val))
            val.backward()
            if k!='original':
                self.assertEqual(sum(v.numel() for v in h.parameters())-sum(v.numel() for v in ref.parameters()),2709)
                self.assertTrue(stats['budget'] and not stats['shortcut'] and stats['pairs']>0)
                self.assertTrue(all(stats[t]>0 for t in ['kv','pos','bias']))
                self.assertGreater(float(h['detail'].content.grad.norm()),0.)
        z=torch.randn(4,21,requires_grad=True)
        null=torch.zeros(4,25)
        a,b,mask,pair=study.loss_parts(z,z,null,study.old.mapping('paired','cpu'),field.prior)
        self.assertEqual(float(a+b),0.)
        self.assertFalse(mask.any() or pair.any())
        self.assertFalse(torch.autograd.grad(a+b,z)[0].any())
        null[:,13]=1.
        _,_,mask,pair=study.loss_parts(z,z,null,study.old.mapping('paired','cpu'),field.prior)
        _,_,wide,_=study.loss_parts(z,z,null,study.old.mapping('paired','cpu'),field.prior,True)
        self.assertTrue((wide|~mask).all() and wide.sum()>mask.sum())
        self.assertTrue(mask[:,9].all() and not mask[:,15:].any())
        self.assertEqual(int(pair.sum()),8)
        self.assertFalse(pair[:,:,15:].any())

    def test_ridge_and_weighted_ap(self):
        x=torch.randn(19,3,7,dtype=torch.double)
        y=torch.randn(19,3,dtype=torch.double)
        r=probe.Ridge()
        for s in (slice(0,7),slice(7,None)):r.add({'bias':x[s]},y[s])
        r.fit()
        for j in range(3):
            u=x[:,j]-x[:,j].mean(0)
            scale=u.square().sum()*.01
            b=torch.linalg.solve(u.T@u+scale*torch.eye(7,dtype=u.dtype),u.T@(y[:,j]-y[:,j].mean()))
            torch.testing.assert_close(r.predict({'bias':x})['probe_bias'][:,j],u@b+y[:,j].mean())
        truth=np.array([1,0,1,0],bool)
        vals=np.array([.3,.3,.2,.6])
        w=np.array([[2,2,4,1],[1,0,1,1],[0,0,0,0]])
        observed=verify.ap_samples(truth,vals,w)
        for i in (0,1):
            self.assertAlmostEqual(observed[i],verify.ap(np.repeat(truth,w[i]),np.repeat(vals,w[i])))
        self.assertEqual(observed[2],0.)

    def test_recheck_uses_only_other_labels(self):
        d=torch.randn(10,21)
        a=consensus(d)
        validate_signal(probe.pair(d).numpy(),probe.pair(a).numpy())
        m=nn.Linear(25,21*128).double()
        x=torch.randn(10,25,dtype=torch.double)
        change=torch.randn(10,21,dtype=torch.double)
        for mode in ('peer','all','self'):
            h=revise_query(m,change,mode)
            try: actual=m(x).view(10,21,128)
            finally:h.remove()
            for i in range(21):
                alt=x.clone()
                if mode!='self':alt[:,4:]+=change
                if mode=='peer':alt[:,4+i]=x[:,4+i]
                if mode=='self':alt[:,4+i]+=change[:,i]
                torch.testing.assert_close(actual[:,i],m(alt).view(10,21,128)[:,i])


if __name__=='__main__':unittest.main()
