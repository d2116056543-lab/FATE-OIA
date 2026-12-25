import unittest

import torch

import ci28_exchange as ex
import ci28_fcrd as ref


class ExchangeTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(789)
        torch.set_num_threads(2)
        self.net=ex.branches(torch.linspace(.005,.55,25),torch.ones(16)/16.,ref.polarities())
        self.raw=torch.randn(4,144,25,1152)
        self.means=self.raw.mean(2)
        self.y=torch.randint(0,2,(4,25)).float()

    def test_exact_swaps(self):
        net=self.net['one']
        a=net['reader']
        with torch.no_grad():
            _,x,i,j,_,_,s,parts,out,_,_=ex.plan(net,self.raw,self.means,1.)
            probe=s.scatter(1,j,-torch.inf).topk(8,1).indices
            gain,new=a.exchange_values(x,parts,a.content(ex.pick(self.raw,probe)),self.y,out)
            direct=[]
            for t in range(8):
                alt=j.clone()
                alt[:,t]=probe[:,t]
                ids=torch.cat((i,alt),1)
                self.assertTrue((torch.diff(ids.sort(1).values,dim=1)>0).all())
                swapped=a.update(x,a.combine(a.content(ex.pick(self.raw,ids)))[0])
                torch.testing.assert_close(new['z'][:,t],swapped['z'],rtol=1.e-5,atol=3.e-6)
                direct.append(ex.risk(swapped,self.y,a.prior)-ex.risk(out,self.y,a.prior))
            torch.testing.assert_close(torch.stack(direct,1),gain,rtol=1.e-5,atol=3.e-6)

    def test_geometry_and_interventions(self):
        c=ex.fine_geometry().reshape(144,25,6)
        self.assertTrue(torch.allclose(c[0,0,:2],torch.tensor([-1.,-1.])))
        self.assertTrue(torch.allclose(c[-1,-1,:2],torch.ones(2)))
        out=ex.audit(self.net['dynamic'],self.raw,self.means,torch.arange(4),ref,1.,True)
        self.assertTrue(torch.equal(out['z'][:,4:],out['no_factor'][:,4:]))
        self.assertTrue(torch.equal(out['z'][:,4:],out['no_direct'][:,4:]))
        for k in ('chosen','wrong_addr','blank_addr'):
            self.assertFalse((out[k][:,:,None]==out['anchors'][:,None,:]).any())
        self.assertTrue(all(t.isfinite().all() for t in out.values()))

    def test_warmup_detach_and_probe_direction(self):
        opt=torch.optim.AdamW(self.net.parameters(),lr=.00075)
        for ep in range(2):
            opt.zero_grad(set_to_none=True)
            noise=torch.randn(4,144)
            for k,net in self.net.items():
                loss,stats=ex.train_arm(net,self.raw,self.means,self.y,torch.tensor([1,2,3,0]),noise,
                                      ep/3 if k=='dynamic' else 0.,ep and k!='one',True)
                self.assertTrue(stats.isfinite().all())
                loss.backward()
                self.assertEqual(net['reader'].post[0].weight.grad.norm().item()>0,ep==1 and k=='dynamic')
            opt.step()
            for key in ('one','mutual'):
                self.assertEqual(all(torch.equal(u,v) for u,v in zip(self.net[key].parameters(),
                                 self.net['dynamic'].parameters())),ep==0)


if __name__=='__main__':
    unittest.main()
