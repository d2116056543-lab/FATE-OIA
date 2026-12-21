"""CPU fixture only. No image encoder, learned network, optimizer or data loading."""
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import torch

from fate_oia.utils.aie_cf_pairs import TrainingSlots
from fate_oia.utils.aie_counterfactual import AIECounterfactualConfig, AIECounterfactualEngine


class TestCounterfactualFixture(unittest.TestCase):
    def setUp(self):
        self.cfg = AIECounterfactualConfig(topk_patches=2, max_control_overlap=1.)
        self.engine = AIECounterfactualEngine(self.cfg)
        self.labels = torch.ones(6, 4)
        self.output = {
            'action_logits_final_train': torch.arange(4.).repeat(6, 1),
            'bounded_contribution': torch.ones(6, 4, 4),
            'evidence_map': torch.arange(16.).repeat(6, 4, 4, 1)/120,
            'reference_point': torch.zeros(6, 4, 4, 2),
            'ego_region_masks': {'upper_traffic_region':torch.ones(16)},
            'patch_tokens_by_layer_raw':torch.ones(6, 1, 16, 2),
            'action_nodes_primary':torch.zeros(6, 4, 2),
            'action_logits_primary':torch.zeros(6, 4),
            'predicate_attention':torch.zeros(6, 2, 16),
            'predicate_probs':torch.zeros(6, 2),
        }
        self.stub = Mock(return_value={'action_logits_final_train':torch.tensor([[.5, .4, .3, .2]])})

    def check_batch(self, plan, log=True):
        return self.engine.run(SimpleNamespace(rerun_action_evidence_from_field=self.stub),
                               self.output, self.labels, list('abcdef'), global_update=7,
                               action_scale=1., action_plan=plan, log_action_contrasts=log)

    def test_legacy_and_balanced_forced_keep_ranked_slot(self):
        for plan, expected in [(None, [3,0,0,1,1,0]), (((2,), (3,), (0,)),[2,0,3,0,0,1])]:
            cf = self.check_batch(plan)
            self.assertEqual([r['action_id'] for r in cf['cases']], expected)
            self.assertEqual([r['ranked'] for r in cf['attempts']], [False,True]*3)
        self.assertEqual(self.check_batch(None,False)['attempts'], [])

    def test_pairs_and_logging_preserve_action_responses(self):
        plan = ((2, 3), (1, 2), (0, 3))
        cf = self.check_batch(plan)
        self.assertEqual(self.stub.call_count, 30)
        self.assertEqual([r['action_id'] for r in cf['cases']], [2,3,1,2,0,3])
        self.assertTrue(all(not r['ranked'] for r in cf['attempts']))
        json.dumps(cf['cases'], allow_nan=False)
        for j, r in enumerate(cf['cases']):
            self.assertEqual(r['overlaps'], [1., 1.])
            for key in ('selected','control','wrong_action','wrong_probe'):
                self.assertEqual(r['action_logits'][key], cf[key+'_logits'][j].tolist())
        plain = self.check_batch(plan,False)
        for key in ('selected_drop','control_drop','supportive_contribution','sufficiency_loss_raw'):
            self.assertTrue(torch.equal(cf[key],plain[key]))

    def test_rejection_never_recycles_slots(self):
        self.output['ego_region_masks']['upper_traffic_region'].zero_()
        slots = TrainingSlots({'action_sampling':'balanced_pairs'}, 20260806)
        cf = self.check_batch(slots.take(6, self.cfg, 4))
        self.assertEqual(self.stub.call_count, 0)
        self.assertEqual(slots.cursor, 3)
        self.assertEqual(len(cf['attempts']), 6)
        self.assertEqual(cf['cf_valid_count'], 0)
        self.assertTrue(all(not row['valid'] for row in cf['attempts']))
        self.assertEqual(sum(cf['cf_invalid_reason_counts'].values()), 6)


if __name__ == '__main__':
    unittest.main()
