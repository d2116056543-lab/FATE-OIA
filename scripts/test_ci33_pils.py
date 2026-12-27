import unittest
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn

import ci28_demand as demand
import ci28_exchange as exchange
from ci28_fcrd import polarities
import ci33_pils as study
import ci33_pils_trial as trial
import ci33_pils_verify as verify
import ci33_query_factor_verify as factor
from ci33_query_factor_rgb import intervention


class TestModes(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(831)

    def test_cross_source_assignment(self):
        y = np.random.default_rng(55).random((400, 25)) > .7
        keys = np.repeat(np.arange(200), 2)
        out, audit = study.donors(y, keys)
        np.testing.assert_array_equal(out[:, :4], y[:, :4])
        for j in range(4):
            cols = 4+np.flatnonzero(np.array(study.old.OWNER)==j)
            np.testing.assert_array_equal(y[:, cols].sum(1), out[:, cols].sum(1))
            self.assertGreater(audit[j]['changed'], 0)
        same, facts = study.donors(y, np.zeros(len(y)))
        np.testing.assert_array_equal(same, y)
        self.assertFalse(any(q['swapped'] for q in facts))

    def test_real_shape_reader_and_gradients(self):
        p = SimpleNamespace(mod=SimpleNamespace(addon=demand,exchange=exchange))
        f = demand.Field(exchange.Field(torch.full((25,),.25),torch.ones(16)/16,polarities()))
        ref = nn.ModuleDict(dict(field=f,detail=study.old.Witness()))
        nets = study.build(ref)
        raw = torch.randn(4,144,25,1152)
        y = (torch.rand(2,25)<.3).float()
        y[:,0]=1.;y[:,4]=torch.tensor([1.,0.]);y[:,2]=torch.tensor([0.,1.])
        y = torch.cat((y, y[:,study.dual.FLIP]))
        p.source_y = y
        g = torch.arange(2).repeat(2)
        with torch.no_grad():
            s = study.routing.extract(p.mod, ref, raw, False)
        parity = trial.degen(p.mod,nets['pils'],s)
        self.assertLess(max(parity.values()), 1.e-6)
        for k in study.ARMS[1:]:
            h = nets[k]
            val, stats, counts = study.objective(p,h,raw,y,g,k,True,True)
            self.assertEqual(counts.numel(),25)
            self.assertEqual(stats['split']>0,k!='capacity')
            self.assertTrue(torch.isfinite(val))
            val.backward()
            self.assertGreater(float(h['detail'].dq.grad.norm()),0)
            self.assertEqual(h['detail'].prototype.grad is None,k=='capacity')
        m = nets['pils']['detail']
        zero,_,mask = study.auxiliary(m,s,y*0,f.prior,'pils')
        self.assertEqual(float(zero),0.)
        self.assertEqual(float(mask),0.)
        z = torch.autograd.grad(zero,m.dq)[0]
        self.assertFalse(bool(z.any()))

    def test_router_audit_rejects_impossible_support(self):
        shape=(3,2,4,3)
        p=np.full(shape,1/3)
        overlap=np.ones(shape)
        union=np.full(shape[:-1],96)
        a=verify.routes(p,np.ones(shape),overlap,union)
        np.testing.assert_allclose(a['information'],0,atol=1.e-14)
        union[0,0,0]+=1
        with self.assertRaises((AssertionError,ValueError,RuntimeError)):
            verify.routes(p,np.ones(shape),overlap,union)

    def test_route_box_matches_all_81_mode_choices(self):
        import itertools
        rng=np.random.default_rng(91)
        states=(np.arange(16)[:,None]>>np.arange(4))&1
        base=rng.normal(size=(5,2,16))
        v=rng.normal(size=(5,2,4,3))
        lo,hi=verify.route_box(base,v,states)
        vals=np.stack([verify.marginal(base+v[:,:,np.arange(4),list(i)]@states.T,states)
                       for i in itertools.product(range(3),repeat=4)])
        np.testing.assert_allclose(lo,vals.min(0),atol=1.e-12)
        np.testing.assert_allclose(hi,vals.max(0),atol=1.e-12)
        weights=rng.dirichlet(np.ones(3),size=(5,2,4))
        mid=verify.marginal(base+(weights*v).sum(-1)@states.T,states)
        self.assertTrue(((lo<=mid)&(mid<=hi)).all())
        a,b=verify.route_box(base,np.ones_like(v),states)
        np.testing.assert_array_equal(a,b)

    def test_query_factor_preserves_unmasked_columns(self):
        d=study.old.Witness().double()
        x=torch.randn(4,25,dtype=torch.double)
        mu=x.mean(0).expand_as(x)
        original=d.rq(x)
        for mode in ('without_peers','without_self','constant','actions','reasons'):
            hook=intervention(d,mu,mode)
            try:
                obs=d.rq(x).reshape(4,21,128)
            finally:
                hook.remove()
            for i in range(21):
                u=x.clone()
                if mode in ('constant','reasons'):
                    u[:,:4]=mu[:,:4]
                if mode in ('constant','actions','without_peers'):
                    u[:,4:]=mu[:,4:]
                if mode=='without_peers':
                    u[:,i+4]=x[:,i+4]
                if mode=='without_self':
                    u[:,i+4]=mu[:,i+4]
                torch.testing.assert_close(d.rq(u).reshape(4,21,128)[:,i],obs[:,i],rtol=0,atol=0)
            torch.testing.assert_close(d.rq(x),original,rtol=0,atol=0)

    def test_factor_paths_both_sufficiency_and_synergy(self):
        y=np.ones((3,25),bool)
        c=np.full((3,2,25),-20.,dtype=float)
        c[:,:,:4]=-1.
        v=c.copy()
        v[0,:,0]=.2
        v[1,:,0]=-.5
        v[:,:,4]=np.array([1.,.2,1.])[:,None]
        edges=np.zeros((4,21))
        edges[0,0]=1.
        d=factor.paths(y,np.zeros(25),c,v,edges)
        for k in ('both_suffice','need_both','late_only'):
            self.assertEqual(d['restore'][k],[1,0])


if __name__ == '__main__':
    unittest.main()
