import unittest
import numpy as np
from fate_oia.engine.ci26_strong_route import fit_rule,select


class RouteTest(unittest.TestCase):
    def test_positive_negative_and_stop(self):
        m = np.full((200,4),-.1)
        y = np.zeros_like(m)
        y[:,2] = 1
        change = np.full_like(m,.15)
        rule = fit_rule(m,y,change,np.arange(len(m))%5)
        ask = select(m,rule['values'])
        self.assertTrue(ask[:,2].all())
        self.assertEqual(int(ask.sum()),200)
        self.assertFalse(select(m*20,rule['values']).any())
        self.assertFalse(select(-m,rule['values']).any())

    def test_single_source_fold_cannot_open_gate(self):
        m = np.full((100,4),-.1)
        y = np.ones_like(m)
        change = np.zeros_like(m)
        change[::5,0] = .15
        r = fit_rule(m,y,change,np.arange(100)%5)
        self.assertEqual(r['positive_leave_one_out'][0,0],4)
        self.assertFalse(select(m,r['values']).any())

    def test_no_output_without_expected_gain(self):
        m = np.full((100,4),.1)
        self.assertFalse(select(m,np.zeros((8,4))).any())
        with self.assertRaises(ValueError):
            fit_rule(m,m>0,m*16,np.arange(100)%5)
