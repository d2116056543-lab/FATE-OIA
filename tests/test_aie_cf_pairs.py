import ast
from itertools import combinations
from pathlib import Path
import random
from types import SimpleNamespace
import unittest

from fate_oia.utils.aie_cf_pairs import TrainingSlots, selected_count, validate_plan


CFG = SimpleNamespace(batch_fraction=0.5, max_actions_per_sample=2, max_atoms_per_event=8)
ROOT = Path(__file__).resolve().parents[1]


def slots(mode='balanced_pairs', seed=20260806):
    return TrainingSlots({'action_sampling': mode}, seed)


class TestSampling(unittest.TestCase):
    def test_legacy_and_bad_mode(self):
        old = TrainingSlots({}, 2)
        old.restore(None)
        self.assertIsNone(old.take(6, CFG, 4))
        self.assertEqual(old.cursor, 0)
        with self.assertRaises(ValueError):
            slots('balnced_pairs')

    def test_pair_coverage_across_tail_batches(self):
        rng = random.getstate()
        s = slots()
        batches = [6, 2, 4, 6, 6, 3, 1, 5, 6]
        plan = sum((s.take(n, CFG, 4) for n in batches), ())
        self.assertEqual([selected_count(n, .5) for n in range(7)], [0, 1, 1, 1, 2, 2, 3])
        self.assertEqual(len(plan), s.cursor)
        for i in range(0, s.cursor - 5, 6):
            self.assertEqual({tuple(sorted(p)) for p in plan[i:i+6]}, set(combinations(range(4), 2)))
        self.assertEqual(random.getstate(), rng)
        self.assertNotEqual(slots(seed=777).take(6, CFG, 4), plan[:3])

    def test_single_slot_rotation(self):
        s = slots('balanced_forced')
        plan = sum((s.take(n, CFG, 4) for n in [6, 6, 4]), ())
        for start in [0, 4]:
            self.assertEqual(set(plan[start:start+4]), {(i,) for i in range(4)})

    def test_resume_after_scheduled_but_unusable_masks(self):
        for mode in ('balanced_pairs', 'balanced_forced'):
            old = slots(mode)
            old.take(6, CFG, 4)
            old.take(4, CFG, 4)
            self.assertEqual(old.cursor, 5)
            restored = slots(mode)
            restored.restore(old.state_dict())
            self.assertEqual(restored.take(6, CFG, 4), old.take(6, CFG, 4))
            for state in [None, {}, slots('legacy').state_dict(), slots(mode, 99).state_dict(),
                          dict(old.state_dict(), cursor=-1), dict(old.state_dict(), version=3)]:
                with self.assertRaises(ValueError):
                    restored.restore(state)

    def test_budget_and_plan_errors(self):
        s = slots()
        with self.assertRaises(ValueError):
            s.take(10, CFG, 4)
        self.assertEqual(s.cursor, 0)
        for pairs in [((1, 1),), ((4, 1),), ((0, 1, 3),), ((1,), (2, 3)), ()]:
            with self.assertRaises(ValueError):
                validate_plan(pairs, 1, 4, 2, 8)
        for args in [(3, 2, 8), (4, 3, 8), (4, 2, 1)]:
            with self.assertRaises(ValueError):
                validate_plan(((0, 3),), 1, *args)

    def test_only_training_requests_a_plan(self):
        source = (ROOT / 'fate_oia/engine/train_aie_oia.py').read_text(encoding='utf8')
        calls = {}
        for fn in ast.parse(source).body:
            if not isinstance(fn, ast.FunctionDef):
                continue
            for c in ast.walk(fn):
                if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and c.func.attr == 'run' and (
                    isinstance(c.func.value, ast.Name) and c.func.value.id == 'cf_engine'
                ):
                    calls[fn.name] = {k.arg for k in c.keywords}
        self.assertEqual(set(calls), {'main', 'collect_logits'})
        # CI26 owns its training loop; the unmodified Replay entry point stays in legacy mode.
        self.assertNotIn('action_plan', calls['main'])
        trainer = (ROOT / 'fate_oia/engine/ci26_base.py').read_text(encoding='utf8')
        planned = {fn.name for fn in ast.walk(ast.parse(trainer)) if isinstance(fn, ast.FunctionDef)
                   for c in ast.walk(fn) if isinstance(c,ast.Call) and isinstance(c.func,ast.Attribute)
                   and c.func.attr=='run' and 'action_plan' in {k.arg for k in c.keywords}}
        self.assertEqual(planned, {'update'})
        self.assertNotIn('action_plan', calls['collect_logits'])
        self.assertNotIn('log_action_contrasts', calls['collect_logits'])


if __name__ == '__main__':
    unittest.main()
