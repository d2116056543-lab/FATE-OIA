"""Regression checks: positive gradients are not evidence of an optimizer update."""
import copy
import unittest
import torch
import ci29_joint as joint
import test_ci29_relation as previous


class Contract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        previous.Contract.setUpClass()
        cls.p,cls.raw=previous.Contract.p,previous.Contract.raw
        cls.matrix=torch.randn(3,384,384)/384**.5

    def test_channel_folding(self):
        h=self.p.net['local']
        actual=joint.proto.canonical(h.r,self.raw,h.geo,self.matrix)
        x=self.raw.unflatten(-1,(3,384))
        mapped=torch.einsum('bcpdi,dih->bcpdh',x,self.matrix).flatten(-2)
        expected=h.r.features(mapped,h.geo.view(9,16,6).flip(1).reshape(144,6))
        torch.testing.assert_close(actual,expected,rtol=1.e-4,atol=2.e-5)

    def test_update_and_controls(self):
        field=copy.deepcopy(self.p.net['field']).requires_grad_(True)
        h=self.p.mod.reader.build(field,self.p.mod.bass)['local']
        arms=['concept','untied','anonymous','identity']
        net=torch.nn.ModuleDict({'field':field,'base':h,**{k:joint.proto.Reader(h,k) for k in arms}})
        y=torch.rand(len(self.raw),25).round()
        opt=torch.optim.AdamW(net.parameters(),lr=.00075,weight_decay=.03)
        for step in (1,2):
            joint.fresh(self.p,net,arms,self.raw,y,step,1,opt,self.matrix)
            counts=joint.update_counts(net,arms,opt,step,1)
            self.assertEqual(counts['global'],step)
            self.assertEqual(counts['concept_named'],step-1)
        with self.assertRaises(ValueError):
            joint.update_counts(net,arms,opt,3,1)
        result=joint.infer(self.p,net,arms,self.raw,self.matrix)
        self.assertEqual(set(result),{'base',*arms,'off','wrong','shift','status'})
        for k in ['wrong','off','shift']:
            self.assertFalse(torch.equal(result['concept'],result[k]))
        state=torch.randn(len(y),8,2,requires_grad=True)
        empty=net['concept'].aux(state,torch.zeros_like(y))
        empty.backward()
        self.assertEqual(float(empty.detach()),0.)
        self.assertFalse(state.grad.any())


if __name__=='__main__':
    unittest.main()
