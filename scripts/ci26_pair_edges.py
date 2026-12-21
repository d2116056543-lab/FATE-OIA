"""Fit one signed partner per reason from training rows; never alter the label order."""
import numpy as np


def association(y):
    y = np.asarray(y, dtype=np.float64)
    if y.ndim != 2 or y.shape[1] != 25 or not np.isin(y, [0, 1]).all():
        raise ValueError('Expected binary action and reason columns')
    a, r = y[:, :4], y[:, 4:]
    support = r.sum(0)
    if np.any(support < 5) or np.any(support >= len(y)):
        raise ValueError('Insufficient support')
    count = r.T @ a
    prior = (a.sum(0) + .5) / (len(y) + 1)
    p = (count + .5) / (support[:, None] + 1)
    # Rank by information when the reason IS present, not by action prevalence.
    gain = p*np.log(p/prior) + (1-p)*np.log((1-p)/(1-prior))
    partner = gain.argmax(1)
    ix = np.arange(len(partner))
    sign = np.sign(p[ix, partner] - prior[partner]).astype(int)
    return dict(n=len(y), support=support.astype(int).tolist(), counts=count.astype(int).tolist(),
                prior=prior.tolist(), p=p.tolist(), gain=gain.tolist(), partner=partner.tolist(),
                sign=sign.tolist())


def funnel(y, m, delta, wrong, mask):
    # Two columns per question, in action, reason order. The gates are nested.
    if y.shape != m.shape or m.shape != delta.shape or wrong.shape != m.shape or m.shape[-1] != 2:
        raise ValueError('Expected two aligned task columns')
    err = (m >= 0) != y
    move = (2*y.astype(float)-1)*delta > 0
    local = (2*y.astype(float)-1)*(delta-wrong) > 0
    ch = (m+delta >= 0) != (m >= 0)
    fix, harm = ch & err, ch & ~err
    double = mask & err.all(-1)
    def n(a):
        return int(a.sum())
    def col(a):
        return (mask[..., None] & a).reshape(-1, 2).sum(0).tolist()
    return dict(n=n(mask), errors=col(err), fixes=col(fix), harms=col(harm),
                positive_repairs=col(fix & y), lost_positives=col(harm & y),
                joint_errors=n(double), joint_direction=n(double & move.all(-1)),
                joint_fix=n(double & fix.all(-1)),
                joint_fix_better_than_sham=n(double & fix.all(-1) & local.all(-1)),
                helps_both_scores=n(mask & move.all(-1)),
                helps_both_over_sham=n(mask & (move & local).all(-1)),
                fix_without_harm=n(mask & fix.any(-1) & ~harm.any(-1)),
                fix_and_harm=n(mask & fix.any(-1) & harm.any(-1)))
