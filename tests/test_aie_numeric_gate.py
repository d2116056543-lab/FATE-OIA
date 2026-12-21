import unittest
import numpy as np
from fate_oia.utils.aie_numeric_gate import REQUIRED, screen


class Gate(unittest.TestCase):
    def setUp(self):
        self.y = np.ones((10,25), bool)
        self.ids = list(range(10))
        self.p = {k: self.y.copy() if k == 'live' else ~self.y for k in REQUIRED}
        self.c = {k: np.ones(10, int)*int(k != 'zero') for k in REQUIRED}

    def check(self):
        return screen(self.ids, self.y, self.p, self.c, reps=20)['numerical_screen_only']

    def test_all_controls_and_both_tasks(self):
        self.assertTrue(self.check())
        self.p['static'][:, :4] = True
        self.assertFalse(self.check())
        self.p['static'][:, :4] = False
        self.p['live'][:, 4:] = False
        self.assertFalse(self.check())

    def test_missing_control_or_label_prevents_pass(self):
        self.y[:, 8] = False
        self.assertFalse(self.check())
        self.y[:, 8] = True
        del self.p['wrong_content'], self.c['wrong_content']
        self.assertFalse(self.check())

    def test_duplicate_prefix_or_invalid_cost_rejected(self):
        self.ids[0] = self.ids[1]
        with self.assertRaises(ValueError): self.check()
        self.ids[0] = 0
        self.c['static'][3] = 4
        with self.assertRaises(ValueError): self.check()
        for k in REQUIRED: self.c[k][3] = 0
        with self.assertRaises(ValueError): self.check()
