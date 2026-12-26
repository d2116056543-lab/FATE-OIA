"""CPU contracts for relation ownership, paired controls and frozen SplitRead."""
from pathlib import Path
import unittest

import numpy as np
import torch
import ci29_parent as parent
import ci29_relation as rel
import ci29_train as train


class Contract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(3)
        torch.manual_seed(282113)
        folder=Path(__file__).resolve().parents[2]/'neon27'/'ci28_splitread01'
        m=parent.read(folder/'manifest.json')
        mod=parent.modules(m,True)
        net=parent.head(mod,folder/'reg_12.pth',False)
        cls.p=parent.SimpleNamespace(net=net,mod=mod,tau=m['tau'])
        cls.raw=torch.randn(5,144,25,1152)
        cls.x=net['field'](cls.raw)
        h=net['local']
        cls.z=mod.reader.update(mod.addon,h,cls.x,*mod.reader.propose(h,cls.raw,cls.x['z']))['z']

    def make(self):
        return rel.Relations(self.p.net['local'],self.p.tau)

    def test_polarity_and_missing(self):
        edge=rel.membership()
        y=torch.zeros(4,25)
        y[0,4+10]=1; y[1,4+16]=1; y[2,4+16]=y[2,4+10]=1
        pos,valid,report=rel.weak_targets(y,edge)
        self.assertEqual(valid[:,3].tolist(),[1,1,0,0])
        self.assertEqual(report[:,3].tolist(),[1,1,1,0])
        self.assertEqual(pos[:2,3].tolist(),[1,0])
        self.assertTrue(torch.equal(edge.abs().sum(0),torch.ones(21)))

    def test_ownership_and_zero(self):
        h=self.make(); plan=h.locate(self.raw,self.x)
        sel=torch.zeros(5,9,dtype=torch.bool);sel[0,4]=True;sel[1,8]=True
        dr=h.read_cells(self.raw,plan,sel)[0].sum(1)
        self.assertTrue(torch.equal(dr!=0,(sel.float()@h.edge.abs()).bool()))
        pred=rel.apply_delta(self.p,self.raw,self.x,dr)
        self.assertTrue(torch.equal(pred[2:],self.z[2:]))
        self.assertTrue(torch.equal(rel.apply_delta(self.p,self.raw,self.x,torch.zeros_like(dr)),self.z))
        self.assertTrue(torch.equal(h.read_cells(self.raw,plan,sel&False)[0],torch.zeros(5,9,21)))
        self.assertFalse((plan['addr'][:,:,:,None]==plan['ctrl'][:,:,None,:]).any())
        self.assertTrue(torch.equal(plan['addr']//16,plan['ctrl']//16))

    def test_no_answer_in_policy(self):
        h=self.make(); v=train.copy.deepcopy(h);v.anonymous=True
        models={'named':h,'visual':v}
        before=train.predict(self.p,models,self.raw,self.x,self.z,7)
        losses=train.step(models,self.raw,self.x,self.z,torch.rand_like(self.z).round())
        losses.sum().backward()
        after=train.predict(self.p,models,self.raw,self.x,self.z,7)
        self.assertTrue(all(torch.equal(before[k],after[k]) for k in before))
        self.assertTrue(all(q.grad is None for q in self.p.net.parameters()))
        for w in [h.a.weight,h.b.weight,h.query.weight,h.policy[2].weight,h.proj[1].weight,h.state.weight]:
            self.assertTrue(torch.isfinite(w.grad).all() and w.grad.norm()>0)

    def test_mirror(self):
        native=self.z.numpy(); flip=native[:,:4][::-1].copy()
        mixed=self.p.mod.full.probabilities(native,flip)
        logits=native.astype(float); logits[:,:4]=.75*logits[:,:4]+.25*flip[:,[0,1,3,2]].astype(float)
        np.testing.assert_array_equal(mixed,1./(1.+np.exp(-logits.clip(-80,80))))


if __name__=='__main__':
    unittest.main()
