import unittest
from pathlib import Path

import torch
import yaml

from fate_oia.models.ci27_evidence import Evidence, observations, utility, authorize
from fate_oia.engine.ci27_objective import train_loss, values


class TestEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(301)
        pred = yaml.safe_load(Path('configs/aie_scene_predicates.yaml').read_text(encoding='utf8'))
        cls.model = Evidence([p['name'] for p in pred['predicates']], 'configs/acpr_reason_predicate_grammar.yaml')
        cls.inputs = (torch.randn(4,3,3600,384,requires_grad=True), torch.rand(4,25,requires_grad=True),
                      torch.full((25,),.5), torch.randn(4,25,3600,requires_grad=True).softmax(-1),
                      torch.rand(4,32,3600).softmax(-1), torch.rand(4,32))
        cls.ref = dict(f=torch.full((25,),.6), den=torch.full((25,),200.), overall=torch.full((25,),.6),
                       total=torch.tensor([800.,4200.]), n=200)

    def test_budget_and_no_future(self):
        m = self.model
        s = m.propose(*self.inputs)
        for p in s['poles']:
            self.assertEqual(p[:,0].unique().numel(),16)
            self.assertTrue((p[:,0]!=p[:,1]).all())
        self.assertTrue((s['identity'][:,:12]<21).all() and (s['identity'][:,12:]>=21).all())
        r = m.route(s,self.ref,torch.tensor([0,1,2,2]))
        self.assertTrue(torch.equal(r['count'], torch.tensor([0,1,2,2])))
        self.assertTrue(torch.equal(r['decision'][0],s['b'][0]))
        self.assertTrue((r['first'][0]==-1).all() and (r['second'][:2]==-1).all())
        self.assertTrue(torch.equal(r['z'][:,0],s['z0']))
        self.assertTrue(torch.equal(r['z'][1,1],r['z'][1,3]))
        self.assertTrue((r['first'][2:]!=r['second'][2:,0,None]).all())
        widths = []
        h = m.proj.register_forward_pre_hook(lambda _, x: widths.append(tuple(x[0].shape)))
        try:
            with torch.no_grad():
                zero = m.route(s,self.ref,0)
                m.route(s,self.ref,torch.tensor([0,1,2,2]))
        finally:
            h.remove()
        self.assertEqual(widths, [(0,2,3,5,384),(0,2,3,5,384),(3,2,3,5,384),(2,2,3,5,384)])
        self.assertTrue(torch.equal(zero['decision'],s['b']))
        # Holding summaries fixed, arbitrary unread raw values must not influence the first choice or one-read verdict.
        raw = s['raw'].clone().normal_()
        one = m.route(s,self.ref,1)
        pixels = m.center[one['first']][...,None]+m.cross
        for i in range(4):
            raw[i,:,pixels[i].flatten()] = s['raw'][i,:,pixels[i].flatten()]
        altered = m.route(dict(s,raw=raw),self.ref,1)
        self.assertTrue(torch.equal(one['a'],altered['a']) and torch.equal(one['q'],altered['q']))
        self.assertTrue(torch.equal(one['b'],altered['b']))
        wrong = m.route(s,self.ref,2,mode='wrong_content',fixed=one)
        orig = m.route(s,self.ref,2,fixed=one)
        self.assertFalse(torch.equal(orig['q'],wrong['q']))
        self.assertTrue(torch.equal(orig['first'],wrong['first']) and torch.equal(orig['second'],wrong['second']))

    def test_losses_and_firewall(self):
        m = self.model
        s = m.propose(*self.inputs)
        target = torch.randint(0,2,(4,25)).float()
        structured = dict(predicate_target=torch.ones(4,32),predicate_map_mask=torch.ones(4,32),
                          predicate_map_target=torch.rand(4,32,3600))
        loss, stats, rollout = train_loss(m,s,target,self.ref,structured,4,2)
        self.assertTrue(loss.isfinite() and all(x.isfinite() for x in stats.values()))
        self.assertTrue((rollout[2]>0).all() and (rollout[3]>0).all())
        loss.backward()
        for key in ['risk','context','summary','meta','proj','semantic','contrast','named',
                    'first','pre','after','interaction','action','reason']:
            gs = [p.grad for p in getattr(m,key).parameters()]
            self.assertTrue(all(g is not None and g.isfinite().all() for g in gs),key)
            self.assertGreater(sum(float(g.abs().sum()) for g in gs),0.,key)
        self.assertGreater(float(m.prototype.grad[21:].abs().sum()),0.)
        self.assertIsNone(self.inputs[0].grad)
        self.assertIsNone(self.inputs[1].grad)

    def test_common_and_contrast(self):
        x = torch.randn(3,2,3,5,32)
        dc, ac = observations(x)
        y = x + torch.randn(3,2,1,1,32)
        dc2, ac2 = observations(y)
        self.assertTrue(torch.allclose(ac,ac2,atol=2e-6))
        self.assertFalse(torch.allclose(dc,dc2))

    def test_price_and_interaction(self):
        b = torch.zeros(4,25,dtype=torch.bool)
        b[1] = True
        q = torch.full((4,25),.5)
        price = utility(b,q,self.ref)
        self.assertTrue((price[0]>0).all() and (price[1]<0).all())
        self.assertTrue(torch.equal(b,authorize(b,q,self.ref,torch.zeros(4,dtype=torch.bool))))
        logits = torch.full((4,4,25),-12.)
        logits[:,3,:2] = 12.
        score, gain = values(logits,torch.ones(4,25),b,self.ref)
        macro = ((122/201-.6)*2)/4
        overall = 484/802-.6
        self.assertAlmostEqual(float(score[0,3,0]),200*(.8*macro+.2*overall),places=5)
        self.assertTrue((gain[:,:3]==0).all())
        self.assertTrue((gain[:,3]>0).all())


if __name__ == '__main__':
    unittest.main()
