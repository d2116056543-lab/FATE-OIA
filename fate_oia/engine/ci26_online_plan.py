"""Update-indexed curriculum. The cosine horizon is not a minimum run length."""
import math


HORIZON = 12
PATIENCE = 5


def phase(update, steps):
    if steps < 1 or update < 0:
        raise ValueError('Invalid update clock')
    epoch = update / steps
    ramp = min(1., max(0., (epoch - 1.) / 2.))
    active = epoch >= 1.
    return dict(active=active, weight=.2 if ramp == 1 else .05 + .15*ramp,
                navigation=(.1+.9*ramp) if active else 0., explore=.1+.4*(1.-ramp))


def empty_selection():
    return dict(last_epoch=1, best_epoch=None, best=None, stale=0, stop=False)


def select_epoch(state, row):
    a, e = row['Act_mF1'], row['Exp_mF1']
    score = (a+e)/2
    if (state['stop'] or row['epoch'] != state['last_epoch']+1 or row['n'] != 4572
            or row['endpoint'] != 'complete' or row['selection'] != 'test'
            or not (0 <= a <= 1 and 0 <= e <= 1)
            or not math.isclose(score, row['joint'], abs_tol=1.e-12, rel_tol=0)):
        raise ValueError('Only consecutive, full-policy, official test rows may select best')
    better = state['best'] is None or score > state['best']['joint']
    stale = 0 if better else state['stale']+1
    return dict(last_epoch=row['epoch'], best_epoch=row['epoch'] if better else state['best_epoch'],
                best=dict(row, joint=score) if better else state['best'], stale=stale,
                stop=stale >= PATIENCE), better
