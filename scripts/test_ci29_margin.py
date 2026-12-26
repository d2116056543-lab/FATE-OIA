"""Small exact checks for the paired label-free interface."""
import unittest
import torch
from ci29_margin import combine


class Contract(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(292)
        s=((torch.arange(16)[:,None]>>torch.arange(4))&1).float()
        self.dep=dict(original_weight=.75,mean=torch.zeros(4),scale=torch.ones(4),coefficient=s,
                      intercept=torch.zeros(16),class_codes=torch.arange(16),
                      action_thresholds=torch.linspace(.25,.45,4),reason_thresholds=torch.linspace(.1,.8,21))
        self.views=[torch.randn(9,k) for k in (25,4,25,4)]
        self.tau=torch.linspace(.04,.76,25).double()

    def test_factorized_states_and_views(self):
        row=combine(*self.views,self.tau,self.dep)
        a,b,c,d=self.views
        split=a.double().clone();legacy=c.double().clone()
        split[:,:4]=.75*a[:,:4].double()+.25*b[:,[0,1,3,2]].double()
        legacy[:,:4]=.75*c[:,:4]+.25*d[:,[0,1,3,2]]
        cuts=torch.cat([self.dep['action_thresholds'],self.dep['reason_thresholds']]).double()
        expected=.75*split+.25*(legacy+self.tau.logit()-cuts.logit())
        torch.testing.assert_close(row['logits'],expected,atol=1e-12,rtol=0.)
        self.assertTrue(torch.equal(row['pred'],expected.sigmoid()>=self.tau))
        singles=[combine(*(v[i:i+1] for v in self.views),self.tau,self.dep)['pred'] for i in range(len(a))]
        self.assertTrue(torch.equal(row['pred'],torch.cat(singles)))

    def test_invalid(self):
        for cuts in (self.tau[:-1],self.tau*0,self.tau*float('nan')):
            with self.assertRaises(ValueError):
                combine(*self.views,cuts,self.dep)
        with self.assertRaises(ValueError):
            combine(*self.views,self.tau,dict(self.dep,original_weight=.5))


if __name__=='__main__':
    unittest.main()
