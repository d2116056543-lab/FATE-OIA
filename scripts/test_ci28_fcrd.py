import copy
import unittest

import torch
from torch import nn

import ci28_fcrd as f
from ci28_replay import plan_controls


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(38)
        cls.coarse=f.Coarse(torch.linspace(.005,.7,25),torch.full((16,),1/16))
        cls.reader=f.Read()
        cls.raw=torch.randn(4,144,25,1152)

    def test_geometry(self):
        v=torch.arange(3600).reshape(1,1,3600,1).expand(-1,3,-1,384)
        actual=f.reducer(v)[0,:,:,0]
        target=torch.tensor([[(i//16*5+j//5)*80+i%16*5+j%5 for j in range(25)] for i in range(144)])
        self.assertTrue(torch.equal(actual,target))

    def test_marginal(self):
        e=torch.randn(40,16,dtype=torch.float64)*6
        s=self.coarse.states
        self.assertTrue(torch.allclose(f.margins(e,s).double().sigmoid(),e.softmax(1)@s.double(),atol=2.e-6))
        self.assertTrue(torch.allclose(f.margins(e+20,s),f.margins(e,s),atol=8.e-6))

    def test_control_isolation(self):
        x=self.coarse(self.raw.mean(2))
        donor=torch.tensor([1,2,3,0])
        live,weight,addr,outside=plan_controls(self.reader,x,donor)
        other=self.reader.plan(x,x['feedback'][donor])
        self.assertTrue(torch.equal(live[0],addr[0]) and torch.equal(live[0],weight[0]))
        self.assertTrue(torch.equal(live[2],weight[2]) and torch.equal(live[1],addr[1]))
        self.assertTrue(torch.equal(other[1],weight[1]) and torch.equal(other[2],addr[2]))
        self.assertFalse((live[2][:,:,None]==outside[:,None,:]).any())
        self.assertTrue((torch.diff(outside.sort(1).values,dim=1)>0).all())

    def test_identity_and_paths(self):
        a=self.reader
        x=self.coarse(self.raw.mean(2))
        plan=a.plan(x,x['feedback'])
        self.assertTrue(torch.equal(a(x,self.raw,plan,flat=True)['z'],x['z']))
        normal=a(x,self.raw,plan)
        direct=a(x,self.raw,plan,no_factor=True)
        indirect=a(x,self.raw,plan,no_direct=True)
        self.assertTrue(torch.allclose(normal['energy']-x['energy'],direct['energy']+indirect['energy']-2*x['energy'],atol=3.e-6))
        self.assertTrue(torch.equal(normal['z'][:,4:],indirect['z'][:,4:]))
        self.assertTrue(torch.equal(normal['z'][:,4:],direct['z'][:,4:]))
        self.assertGreater(normal['direct'].abs().max().item(),0.)
        self.assertGreater(normal['factor'].abs().max().item(),0.)
        with self.assertRaises(ValueError):
            f.nearest(x['z'],torch.zeros(4,dtype=torch.long))

    def test_same_start_and_feedback(self):
        model=nn.ModuleDict(dict(coarse=copy.deepcopy(self.coarse),plain=copy.deepcopy(self.reader),live=copy.deepcopy(self.reader)))
        opt=torch.optim.AdamW(model.parameters(),lr=.00075)
        g=torch.arange(4)
        label=torch.randint(2,(4,25)).float()
        f.train_batch(model,opt,self.raw,label,g,0.,True)
        self.assertTrue(all(torch.equal(p,q) for p,q in zip(model['plain'].parameters(),model['live'].parameters())))
        f.train_batch(model,opt,self.raw,label,g,1.,False)
        self.assertGreater(model['live'].prioritize.weight.grad.norm().item(),0.)
        self.assertGreater(model['live'].adjust.weight.grad.norm().item(),0.)
        self.assertEqual(model['plain'].adjust.weight.grad.norm().item(),0.)
        result=f.audit(model,self.raw,g,True)
        self.assertEqual(result['live'].shape,(4,25))
        self.assertFalse((result['source']==g).any())
        self.assertFalse(torch.equal(result['base'],result['live']))
        self.assertTrue(all(torch.isfinite(v).all().item() for v in result.values()))


if __name__=='__main__':
    unittest.main()
