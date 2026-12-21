import unittest
import numpy as np
from fate_oia.utils.aie_joint_source import audit_links, path_effects


class LinkAudit(unittest.TestCase):
    def setUp(self):
        self.names = ['scene-%s' % i for i in range(6)]
        self.y = np.zeros((6,25),bool)
        self.y[:,2] = True
        self.ids = np.tile([2,17],(6,1))
        self.source = np.tile([1,1],(6,1))
        self.mask = np.ones(6,bool)
        self.polarity = np.tile([1,-1],(6,1))
        p = np.full((6,25),.5)
        self.arms = {k:p.copy() for k in ('live','matched','wrong_identity','wrong_sign','wrong_content',
                                         'fixed_replacement','rerouted_replacement')}
        self.arms['live'][:,2] = .6
        self.arms['live'][:,17] = .45
        self.arms['matched'][:] = self.arms['live']
        self.arms['fixed_replacement'][:,2] = .55

    def audit(self):
        return audit_links(self.names,self.y,self.ids,self.source,self.polarity,self.mask,self.arms)

    def test_effects_and_total(self):
        a,b,c = (self.arms[k] for k in ('live','fixed_replacement','rerouted_replacement'))
        d=path_effects(a,b,c)
        np.testing.assert_allclose(d['fixed']+d['via_route'],d['total'],atol=1e-15)
        np.testing.assert_allclose(d['via_route'][:,2],.05)
        result=self.audit()
        self.assertEqual(result['joint_all_controls'],6)
        self.assertTrue(result['diagnostic_positive'])
        self.assertAlmostEqual(result['controls']['matched']['min_mean'],.05)

    def test_different_images_cannot_fake_joint_success(self):
        self.arms['live'][::2,2]=.5
        self.arms['live'][1::2,17]=.5
        self.arms['matched'][:] = self.arms['live']
        q=self.audit()
        self.assertEqual(q['joint_all_controls'],0)
        self.assertTrue(min(q['controls']['matched']['task_mean'])>0.)
        self.assertFalse(q['diagnostic_positive'])

    def test_no_link_no_claim_and_cost_of_low_coverage(self):
        self.mask[:4]=False
        q=self.audit()
        self.assertAlmostEqual(q['claim_coverage'],1/3)
        self.assertAlmostEqual(q['joint_coverage'],1/3)
        self.mask[:]=False
        self.assertFalse(self.audit()['diagnostic_positive'])

    def test_separate_sources_or_missing_arm_do_not_pass(self):
        self.source[0,0]=4
        with self.assertRaises(ValueError): self.audit()
        self.source[0,0]=1
        del self.arms['wrong_content']
        with self.assertRaises(ValueError): self.audit()

    def test_no_future_inconsistent_or_nonfinite_rows(self):
        self.ids[1,1]=3
        with self.assertRaises(ValueError): self.audit()
        self.ids[1,1]=17
        self.names[2]=self.names[0]
        with self.assertRaises(ValueError): self.audit()
        self.names[2]='scene-2'
        self.arms['matched'][4,2]=np.nan
        with self.assertRaises(ValueError): self.audit()

    def test_strong_margins_do_not_override_one_bad_control(self):
        self.arms['wrong_identity'][:,17]=.4
        q=self.audit()
        self.assertFalse(q['diagnostic_positive'])
        self.assertLess(q['controls']['wrong_identity']['min_mean'],0.)
        self.assertEqual(q['joint_all_controls'],0)

    def test_faithful_to_model_does_not_mean_correct(self):
        self.y=~self.y
        q=self.audit()
        self.assertEqual(q['joint_all_controls'],6)
        self.assertEqual(q['truth_joint_all_controls'],0)
        self.assertFalse(q['diagnostic_positive'])
        self.polarity[0,0]=0
        with self.assertRaises(ValueError): self.audit()

    def test_matching_source_must_beat_matched_deletion(self):
        self.arms['matched'][:]=self.arms['rerouted_replacement']
        self.assertFalse(self.audit()['diagnostic_positive'])
        self.assertEqual(self.audit()['joint_all_controls'],0)


if __name__=='__main__':
    unittest.main()
