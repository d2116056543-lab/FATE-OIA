import unittest

import numpy as np
from ci32_verify import decisions, recount, strata, longitudinal
from ci32_modes import positive_modes
from ci32_challenge import moves
from ci32_role_audit import auc, capacity
from ci32_replace import replace
from ci32_adapt_verify import gates, projections


class TestLedger(unittest.TestCase):
    def test_projection_audit_rejects_hidden_conflict(self):
        fields=['cos','retention','relative_norm','relative_dot','task_norm','predicate_norm']
        a=[-.6,.8,.25,0.,2.,1.]
        report=dict(keys=fields,rows={},means={})
        for k in ('real','displaced'):
            report['rows'][k]=[a[:] for _ in range(389)]
            report['means'][k]=dict(zip(fields,a),conflict=1.,tiny=0.)
        self.assertEqual(projections(report)['real']['conflict'],1.)
        report['rows']['real'][18][3]=-.05
        with self.assertRaises(AssertionError): projections(report)
        report['rows']['real'].pop()
        with self.assertRaises(ValueError): projections(report)

    def test_proposal_must_beat_displaced(self):
        keys=['baseline','plain','displaced','real']
        scores={k:dict(f1=[.745,0.,.47],mAP=[.81],equal_tp=[0]) for k in keys}
        scores['real']=dict(f1=[.750,0.,.47],mAP=[.82],equal_tp=[4],
                            per_label=dict(corrected=[2,0,5,2],harmed=[1,0,1,1]))
        near=dict(joint=dict(real=.60,plain=.56,displaced=.58))
        stats={'real':dict(tiny=0.,cos=-.01)}; ious=dict(real=.40,baseline=.395)
        self.assertTrue(gates(scores,stats,near,ious)['advance'])
        near['joint']['displaced']=.60
        self.assertFalse(gates(scores,stats,near,ious)['advance'])
        near['joint']['displaced']=.57
        scores['real']['f1'][2]=.469
        self.assertFalse(gates(scores,stats,near,ious)['advance'])

    def test_message_replacement(self):
        rng=np.random.default_rng(10)
        base=rng.normal(size=(8,25)); raw=rng.normal(size=(8,21))
        edges=np.zeros((4,21)); edges[2,10]=.4; edges[3,11]=-.6
        np.testing.assert_array_equal(replace(base,raw,base[:,4:],edges),base)
        updated=base[:,4:]+.7
        test=replace(base,raw,updated,edges)
        np.testing.assert_array_equal(test[:,:2],base[:,:2])
        self.assertTrue((test[:,2]>base[:,2]).all() and (test[:,3]<base[:,3]).all())
        shifted=base.copy(); shifted[:,4:]+=3.
        np.testing.assert_allclose(test[:,:4],replace(shifted,raw,updated+3.,edges)[:,:4],rtol=0,atol=1e-14)

    def test_rank_ties(self):
        y=[0,1,0,1]
        for values,target in [([0,1,1,2],.875),([0,1,0,1],1.),([1,0,1,0],0.),([1]*4,.5)]:
            self.assertEqual(auc(y,values),target)
        self.assertIsNone(auc([1,1],[1,2]))
        with self.assertRaises(ValueError): auc(y,[1.,2.,3.,np.nan])

    def test_routing_envelope(self):
        y,base,real,lo,hi=[np.array(a,dtype=bool)[:,None] for a in
            ([1,1,0,0,1],[0,0,0,0,0],[0,0,1,1,1],[0,0,1,0,1],[1,0,1,1,1])]
        report=capacity(y,base,real,lo,hi)
        self.assertEqual(report['routing_only']['macro'],4./6)
        self.assertEqual(report['routing_or_skip']['macro'],4./5)
        self.assertEqual(report['counts']['unreachable'],[1])
        self.assertEqual(report['counts']['forced_harm'],[1])
        self.assertEqual(report['counts']['routing_missed'],[1])
        self.assertEqual(report['counts']['avoidable_harm'],[1])
        with self.assertRaises(ValueError): capacity(y,base,real,hi,lo)

    def setUp(self):
        self.y=np.zeros((4,25),dtype=bool)
        self.y[:,2]=True
        self.y[[1,3],13]=True
        self.y[[2,3],19]=True
        self.base=self.y.copy()
        self.base[0,2]=False
        self.base[1,3]=True
        self.now=self.y.copy()
        self.now[2,2]=False
        self.now[3,3]=True

    def test_bits_and_padding(self):
        p=np.packbits(self.base^self.now,axis=1)
        np.testing.assert_array_equal(decisions(p,self.base),self.now)
        p[0,3]|=1
        with self.assertRaises(ValueError): decisions(p,self.base)
        with self.assertRaises(ValueError): decisions(p[:1],self.base)

    def test_directions(self):
        s=strata(self.y,self.base,self.now)
        self.assertEqual([s[k]['total'] for k in s],[5,1,1,1])
        self.assertEqual(s['unreported']['rescued_fn'],1)
        self.assertEqual(s['restriction_only']['added_fn'],1)
        self.assertEqual(s['unreported']['removed_fp'],1)
        self.assertEqual(s['unreported']['added_fp'],1)
        r=recount(self.y,self.base,self.now)
        self.assertEqual(r['corrected'],[2,0])
        self.assertEqual(r['harmed'],[2,0])

    def test_oracle_and_negative_control(self):
        r=moves(self.y,self.base,self.now,self.now)
        self.assertEqual(r['unique_fixes_vs_plain'],[0,0])
        self.assertEqual(r['unique_harms_vs_plain'],[0,0])
        self.assertEqual(r['oracle_only'],recount(self.y,self.base,self.y)['f1'])

    def test_overlap_and_missing_labels(self):
        self.y[0,[1,7,11]]=True
        self.y[1,1]=True
        self.y[2,11]=True
        modes=positive_modes(self.y)
        np.testing.assert_array_equal(modes[:,1],[[1,1],[0,1],[0,0],[0,0]])
        np.testing.assert_array_equal(modes.any(-1),self.y[:,:4])
        stats=longitudinal(self.y,self.base,self.y)
        self.assertEqual(stats['both']['fixed_with_any_true_stop_reason'],1)
        self.assertEqual(stats['no_report']['fixed'],1)
        self.assertEqual(stats['both_fixed_1_7'],1)


if __name__=='__main__': unittest.main()
