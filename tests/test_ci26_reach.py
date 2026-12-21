import itertools
import unittest

import numpy as np

from fate_oia.engine.ci26_reach import minimum,ceiling


class TestReach(unittest.TestCase):
    def test_minimum_matches_exhaustive_edit_choices(self):
        c = np.array([[1,0,3],[2,3,1],[3,1,0]])
        outcomes = []
        for a in itertools.product(*(range(i+1) for i in c[2])):
            for b in itertools.product(*(range(i+1) for i in c[1])):
                outcomes.append((sum(a)+sum(b),ceiling(c,np.asarray(a),np.asarray(b))['macro']))
        for target in [0.,.36,.4,.5,.75,.99,1.]:
            self.assertEqual(minimum(c,target),min(k for k,v in outcomes if v>=target))

    def test_impossible_edits_fail_closed(self):
        c = np.array([[3],[1],[2]])
        with self.assertRaises(ValueError):
            ceiling(c,np.array([3]),np.array([0]))
        self.assertIsNone(minimum(c,1.,cap=2))
