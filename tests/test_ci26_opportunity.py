import unittest

import numpy as np

from fate_oia.engine.ci26_opportunity import bounds, stages


class TestJointOpportunity(unittest.TestCase):
    def setUp(self):
        self.links = np.zeros((4,21),bool)
        self.links[0,0] = True
        y = np.zeros((2,25),bool)
        y[:,[0,4]] = True
        perm = np.zeros((2,100,25),bool)
        perm[:,:2,[0,4]] = True
        delta = np.zeros(perm.shape)
        delta[0,0,0] = delta[0,1,4] = .3
        delta[1,:2,[0,4]] = .3
        crossed = delta>.2
        self.batch = dict(margin=np.full(y.shape,-.2),truth=y,proposal=delta,permission=perm,
                          legal=np.ones((2,100),bool),spent=np.zeros(2),undo=np.zeros((2,100),bool),
                          grant=perm.copy(),approved=crossed.copy(),unsupported=np.zeros_like(perm),crossing=crossed)

    def test_two_separate_corrections_do_not_form_a_pair(self):
        row = stages(self.batch,self.links,1.5)
        self.assertEqual(row['joint_wrong_near'],2)
        self.assertEqual(row['nominated_both_correct'],2)
        self.assertEqual(row['cross_action_correct'],2)
        self.assertEqual(row['cross_reason_correct'],2)
        self.assertEqual(row['cross_both_correct'],1)
        self.assertEqual(row['granted_both_correct'],1)
        self.batch['grant'][:,:,4] = False
        self.assertEqual(stages(self.batch,self.links,1.5)['granted_both_correct'],0)

    def test_weak_correct_direction_is_not_a_crossing(self):
        self.batch['proposal'][0,0,4] = .14
        r = stages(self.batch,self.links,1.5)
        self.assertEqual(r['half_distance_both_correct'],2)
        self.assertEqual(r['cross_both_correct'],1)
        with self.assertRaisesRegex(ValueError,'association'):
            stages(self.batch,~self.links,1.5)

    def test_bounds_ignore_saturated_and_semantically_unlinked_pairs(self):
        p = np.full((2,25),.43)
        p[0,0] = 0
        y = self.batch['truth'].copy()
        y[1,[4,5]] = False,True
        row = bounds(p,np.full(25,.5),y,self.links,1.5)
        self.assertEqual(row['unrestricted']['both_images'],2)
        self.assertEqual(row['unrestricted']['linked_images'],1)
        self.assertEqual(row['within_amplitude']['linked_images'],0)
