import unittest

import numpy as np

from fate_oia.engine.ci26_gap import matched_hits
from fate_oia.engine.ci26_prefix import groups, summarize


class Diagnostics(unittest.TestCase):
    def test_tied_prediction_volume_is_not_broken_using_the_label(self):
        p = np.array([.85,.33,.33,.33,.25])
        y = np.array([1,0,1,0,1])
        self.assertAlmostEqual(matched_hits(p,y,2),1+1/3)
        self.assertAlmostEqual(matched_hits(p[::-1],y[::-1],2),1+1/3)
        self.assertEqual(matched_hits(p,y,0),0)
        self.assertEqual(matched_hits(p,y,5),3)

    def test_prefix_is_not_the_image(self):
        _,related = groups(['x_3.jpg','y.jpg'],['x.jpg'])
        self.assertEqual(related.tolist(),[True,False])
        with self.assertRaises(ValueError):
            groups(['a.jpg'],['a.jpg'])

    def test_repair_and_harm_are_label_counts(self):
        y = np.zeros((3,25),dtype=bool)
        b = y.copy()
        b[1,:3] = True
        live = y.copy()
        live[2,7:9] = True
        row = summarize(y,b,live)
        self.assertEqual(row['corrected'],[3,0])
        self.assertEqual(row['harmed'],[0,2])
