"""End-to-end head checks with the actual frozen parent and synthetic CPU patches."""
import unittest
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

import ci29_cross as cross
import ci29_parity as parity
import test_ci29_relation as previous


class Contract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        previous.Contract.setUpClass()
        old=previous.Contract
        cls.p,cls.raw,cls.x,cls.z=old.p,old.raw,old.x,old.z
        p=cls.p; f=p.net['field']; h=p.net['local']
        parent=p.mod.reader.update(p.mod.addon,h,cls.x,*p.mod.reader.propose(h,cls.raw,cls.x['z']))
        p.anchors=torch.cat((cls.z,parent['energy']),1)[:,None].repeat(1,2,1)
        p.fold=torch.arange(len(cls.z))%4; p.group=torch.arange(len(cls.z))
        p.bias=f.prior[4:].logit().repeat(4,1); p.signs=(f.signs*F.softplus(f.factor)).repeat(4,1,1)
        cls.y=torch.rand_like(cls.z).round()

    def test_folds_and_identity(self):
        groups=['x','x','y','z','q','p','z','a']; idx=list(range(7))
        f=cross.fold.folds(groups,idx)
        self.assertEqual(f[0],f[1]);self.assertEqual(f[3],f[6]);self.assertEqual(f[-1],-1)
        p=SimpleNamespace(fit=idx,ds=SimpleNamespace(samples=[SimpleNamespace(file_name=str(i)) for i in idx]))
        names=np.array(idx).astype(str); data=np.zeros((7,2,41))
        cross.validate_rows(p,f,np.array(idx),names,f[idx],data)
        with self.assertRaises(ValueError):
            cross.validate_rows(p,f,np.array(idx),names[::-1],f[idx],data)
        with self.assertRaises(ValueError):
            cross.validate_rows(p,f,np.array(idx),names,(f[idx]+1)%4,data)

    def test_reflection(self):
        x=torch.randn(1,3,45,80,384)
        raw=self.p.mod.source.reducer(x.flatten(2,3))
        self.assertTrue(torch.equal(parity.mirror(raw),self.p.mod.source.reducer(x.flip(3).flatten(2,3))))
        self.assertTrue(torch.equal(parity.mirror(parity.mirror(raw)),raw))
        z=parity.layers(raw); gram=z.transpose(1,2)@z
        t=parity.solve(gram,gram,z.shape[1])
        self.assertLess(float((parity.compare(raw,raw,t)-1).abs().max()),1.e-5)

    def test_equal_init_and_no_leak(self):
        p=self.p; models=cross.build(p); h=models['scope']
        for k,model in models.items():
            self.assertTrue(all(torch.equal(q,h.state_dict()[n]) for n,q in model.state_dict().items()))
        loss,action=h.loss(p,self.raw,self.raw.mean(2),p.anchors[:,0],self.y,p.bias[p.fold],p.signs[p.fold],False,p.group)
        action.backward()
        self.assertGreater(float(h.action.out.weight.grad.norm()),0.)
        self.assertTrue(all(q.grad is None for q in [*h.reason.parameters(),*h.state.parameters(),*h.report.parameters()]))
        models.zero_grad(set_to_none=True)
        losses=cross.objective(p,models,self.raw,range(len(self.y)),self.y)
        self.assertTrue(torch.isfinite(losses).all()); self.assertTrue(torch.equal(losses[0],losses[1]))
        losses.sum().backward(); cross.clip(models)
        for mod in (h.action,h.reason):
            for q in (mod.query.weight,mod.keys.weight,mod.proto,mod.low.weight,mod.high.weight,mod.out.weight):
                self.assertGreater(float(q.grad.norm()),0.)
        self.assertTrue(all(q.grad is None for q in p.net.parameters()))
        self.assertGreater(float(h.bridge.grad.norm()),0.)

    def test_replay_and_interventions(self):
        models=cross.build(self.p)
        d=cross.predict(self.p,models,self.raw,self.x,self.z,1)
        for key in cross.DESIGN['arms']:
            self.assertTrue(torch.isfinite(d[key]).all()); self.assertEqual(d[key].shape,self.z.shape)
        for key in ['ai','ri']:
            n,f=d[key].long().chunk(2,-1)
            self.assertTrue(torch.equal(n//16,f//16));self.assertFalse((n[:,:,:,None]==f[:,:,None,:]).any())
        self.assertTrue(torch.equal(d['base'],self.z))
        self.assertTrue(torch.equal(d['scope'],d['seen']))
        self.assertFalse(torch.equal(d['scope'],d['wrong']))
        self.assertTrue(torch.equal(d['scope'][:,4:],d['bridge'][:,4:]))
        self.assertTrue(torch.equal(d['direct'][:,4:],self.z[:,4:]))
        h=models['scope']; r=h(self.raw,self.raw.mean(2),self.z)
        a=torch.zeros_like(r['state']); zero=torch.zeros(len(a),dtype=torch.long)
        self.assertEqual(h.intervention(r,a,a,zero,False).item(),0.)


if __name__=='__main__':
    unittest.main()
