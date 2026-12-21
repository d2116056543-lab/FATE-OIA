"""Training-only counterfactual allocation, independent of update number and model RNG."""
from __future__ import annotations

from functools import lru_cache
from itertools import combinations
from random import Random


def selected_count(batch: int, fraction: float) -> int:
    return min(batch, max(1, int(batch * fraction)))


@lru_cache(maxsize=32)
def _block(mode, seed, index):
    if mode == 'balanced_forced':
        items = [(i,) for i in range(4)]
        Random('%d:%d:4' % (seed, index)).shuffle(items)
        return tuple(items)
    # Every unordered pair occurs once per six scheduled images, even across epochs.
    rng = Random('cf-pairs-v1:%d:%d' % (seed, index))
    pairs = list(combinations(range(4), 2))
    rng.shuffle(pairs)
    return tuple(p[::-1] if rng.getrandbits(1) else p for p in pairs)


def validate_plan(plan, count, actions, slots, budget):
    if actions != 4 or slots != 2 or budget < count * slots:
        raise ValueError('Balanced sampling requires four actions and two untruncated slots per image')
    if len(plan) != count or len({len(row) for row in plan}) > 1:
        raise ValueError('Invalid counterfactual plan size')
    for row in plan:
        if len(row) not in (1, 2) or len(set(row)) != len(row) or any(
            type(i) is not int or not 0 <= i < actions for i in row
        ):
            raise ValueError('Invalid counterfactual action IDs')


class TrainingSlots:
    def __init__(self, config, seed):
        self.mode = config.get('action_sampling', 'legacy')
        if self.mode not in ('legacy', 'balanced_forced', 'balanced_pairs'):
            raise ValueError('Unknown counterfactual.action_sampling: %s' % self.mode)
        self.seed = int(seed)
        self.cursor = 0

    def state_dict(self):
        return dict(version=1, mode=self.mode, seed=self.seed, cursor=self.cursor)

    def restore(self, state):
        if state is None and self.mode == 'legacy':
            return
        if not isinstance(state, dict) or type(state.get('cursor')) is not int or state['cursor'] < 0:
            raise ValueError('Missing or invalid counterfactual cursor')
        if state != dict(self.state_dict(), cursor=state['cursor']):
            raise ValueError('Counterfactual sampler changed on resume')
        self.cursor = state['cursor']

    def take(self, batch, config, actions):
        if self.mode == 'legacy':
            return None
        count = selected_count(batch, config.batch_fraction)
        size = 4 if self.mode == 'balanced_forced' else 6
        plan = tuple(_block(self.mode, self.seed, i // size)[i % size]
                     for i in range(self.cursor, self.cursor + count))
        validate_plan(plan, count, actions, config.max_actions_per_sample, config.max_atoms_per_event)
        # Rejected masks still consume their scheduled positions.
        self.cursor += count
        return plan
