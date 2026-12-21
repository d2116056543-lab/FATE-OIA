import unittest

import numpy as np

from ci26_map_bridge import crossed_gain,source_intervals


class MapBridgeTest(unittest.TestCase):
    def test_site_or_context_only(self):
        a = np.zeros((3,2))
        y = np.ones_like(a)
        u = crossed_gain(a,y,a,y,a,y)
        v = crossed_gain(a,y,a,a,y,y)
        self.assertTrue((u['site']>0).all() and not u['context'].any())
        np.testing.assert_array_equal(u['site'],v['context'])
        np.testing.assert_array_equal(u['context'],v['site'])

    def test_interaction_split_and_direction(self):
        z = np.zeros((8,2))
        y = np.ones_like(z)
        e = crossed_gain(z,y,z,z,z,-y)
        self.assertTrue((e['total']<0).all())
        np.testing.assert_allclose(2*e['context'],e['interaction'])
        np.testing.assert_allclose(e['site'],e['context'])

    def test_masked_source_bootstrap(self):
        ids = ['a','a','b']
        values = np.array([[1.,3.],[2.,0.],[3.,0.]])
        mask = values>0
        self.assertEqual(source_intervals({'x':values},~(mask|~mask),ids,4),{})
        a = source_intervals({'x':values},mask,ids,4)
        self.assertEqual(a['x']['mean'],2.25)
        self.assertEqual(a['x']['ci975'],[2.,3.])


if __name__=='__main__':
    unittest.main()
