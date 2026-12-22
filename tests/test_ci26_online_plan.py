from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fate_oia.engine import ci26_online_plan as plan


class TestCurriculum(unittest.TestCase):
    def test_full_policy_is_live_in_epoch_two(self):
        self.assertFalse(plan.phase(536, 537)['active'])
        opening = plan.phase(537, 537)
        self.assertTrue(opening['active'])
        self.assertGreater(opening['weight'], 0.)
        self.assertGreater(opening['navigation'], 0.)
        steady = plan.phase(3*537, 537)
        self.assertEqual(steady['weight'], .2)
        self.assertEqual(steady['navigation'], 1.)
        self.assertLess(steady['explore'], opening['explore'])
        self.assertGreater(steady['explore'], 0.)
        self.assertEqual(steady, plan.phase(10*537, 537))

    def score(self, epoch, a, e, endpoint='complete'):
        return dict(epoch=epoch, Act_mF1=a, Exp_mF1=e, joint=(a+e)/2,
                    n=4572, selection='test', endpoint=endpoint)

    def test_exact_five_and_no_cross_epoch_picking(self):
        state = plan.empty_selection()
        state, _ = plan.select_epoch(state, self.score(2, .72, .40))
        for epoch in range(3, 7):
            state, better = plan.select_epoch(state, self.score(epoch, .73, .38))
            self.assertFalse(better or state['stop'])
        state, better = plan.select_epoch(state, self.score(7, .72, .40))
        self.assertTrue(state['stop'])
        self.assertFalse(better)
        self.assertEqual(state['best_epoch'], 2)
        self.assertEqual(state['stale'], 5)

    def test_improvement_resets_and_resume_keeps_state(self):
        import json
        state = plan.empty_selection()
        for epoch in range(2, 7):
            state, _ = plan.select_epoch(state, self.score(epoch, .72, .40))
        restored = json.loads(json.dumps(state))
        state, better = plan.select_epoch(restored, self.score(7, .73, .41))
        self.assertTrue(better)
        self.assertEqual(state['stale'], 0)
        self.assertEqual(state['best_epoch'], 7)
        self.assertFalse(state['stop'])

    def test_no_probes_partial_or_duplicate_epochs(self):
        state = plan.empty_selection()
        row = self.score(2, .72, .40)
        for key, bad in [('endpoint','initial_with_probe'), ('selection','val'), ('n',60),
                         ('joint',.97), ('Act_mF1',float('nan')), ('epoch',3)]:
            with self.assertRaises(ValueError):
                plan.select_epoch(state, dict(row, **{key:bad}))
        state, _ = plan.select_epoch(state, row)
        with self.assertRaises(ValueError):
            plan.select_epoch(state, row)


if __name__ == '__main__':
    unittest.main()
