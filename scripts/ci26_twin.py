"""Test conditional evidence left unused by the deployed two-view single-frame model."""
import numpy as np

from ci26_factor_bank import GROUPS, TARGET
from ci26_net_gate import logit, ref, ridge, sigmoid, standardize, utility


MIRROR = np.r_[0, 1, 3, 2, 4:13, 16:19, 13:16, 22:25, 19:22]
JOINT = ('live', 'wrong', 'alien', 'no_private', 'no_grammar', 'null')
ARMS = ('original', 'mirror', 'pre', *JOINT)


def specialist(j):
    # A lateral action reads both supporting and opposing groups. A reason reads
    # its own siblings plus the groups with the same action, never a true label.
    action = j if j < 4 else next(TARGET[k] for k,(a,b) in enumerate(GROUPS) if a <= j-4 < b)
    reasons = [4+r for k,(a,b) in enumerate(GROUPS) if TARGET[k] == action for r in range(a, b)]
    return action, reasons


def measurements(data, j):
    a, r = specialist(j)
    def view(key, wrong=False, private=True, grammar=True):
        col = np.r_[a, r]
        if key == 'flipped' and not wrong:
            col = MIRROR[col]
        x = data[key][:, :, col]
        # Keep the source of the useful reason-to-action path distinct from its
        # later updates. No directly reflected action scalar in the mirror arm.
        parts = [x[:, 0, 1:]]
        if grammar:
            parts.append(x[:, 1, 1:])
        if private:
            parts.append(x[:, 2, 1:])
        if key == 'original':
            parts.append(x[:, :, 0])
        return np.column_stack(parts)
    left, right = view('original'), view('flipped')
    return dict(original=left, mirror=right, live=np.c_[left, right], wrong=np.c_[left, view('flipped', True)],
                no_private=np.c_[view('original', private=False), view('flipped', private=False)],
                no_grammar=np.c_[view('original', grammar=False), view('flipped', grammar=False)])


def propose(data, fit, rows, labels, source, arms=ARMS):
    if (len(np.intersect1d(fit, rows)) or set(source[fit]) & set(source[rows]) or
            labels.shape != (len(fit), 25) or labels.dtype != bool or 'y' in data):
        raise ValueError('Source overlap or wrong targets')
    z = data['z'].astype(float)
    m = data['m'].astype(float)
    a = np.c_[np.ones(len(m)), standardize(z.clip(-10,10), fit)]
    f, den = ref(labels, m[fit]>=0)
    f_global = [2*(labels[:, sl] & (m[fit, sl]>=0)).sum()/max(1, den[sl].sum())
                for sl in (slice(4), slice(4,None))]
    d = {k:np.zeros((len(rows), 25)) for k in arms}
    prob = np.zeros_like(d['live'])
    for j in range(25):
        y = labels[:,j]
        pre = z[:,j]+a@logit(a[fit], y, z[fit,j], 180.)
        prob[:,j] = pre[rows]
        d['pre'][:,j] = pre[rows]-z[rows,j]
        v = measurements(data, j)
        for k in ('original', 'mirror', 'live', 'no_private', 'no_grammar'):
            x = v[k].astype(float)
            expected = a@ridge(a[fit], x[fit], 50.)
            residual = x-expected
            scale = residual[fit].std(0).clip(.05)
            def code(raw):
                return (raw/scale).clip(-4,4)
            w = logit(code(residual[fit]), y, pre[fit], 120.)
            d[k][:,j] = code(residual[rows])@w
            if k == 'live':
                d['wrong'][:,j] = code(v['wrong'][rows]-expected[rows])@w
                d['alien'][:,j] = code(residual[data['donor'][rows,j]])@w
                d['null'][:,j] = code(np.zeros_like(residual[rows]))@w
    out = {}
    for k, delta in d.items():
        delta = np.clip(delta, -1.5, 1.5)
        old = m[rows]>=0
        cross = old != (m[rows]+delta>=0)
        p = sigmoid(prob if k == 'pre' else prob+delta)
        val = utility(f, den, old, p)
        macro = val / np.r_[np.full(4,4.), np.full(21,21.)]
        micro = utility(np.repeat(f_global,[4,21]), np.repeat([den[:4].sum(),den[4:].sum()],[4,21]), old, p)
        accepted = cross & (macro>0) & (micro>=0) & (den>=10)
        out[k] = dict(delta=delta, cross=cross, accepted=accepted, value=np.where(accepted, macro, 0.))
    if out['null']['cross'].any() or out['null']['delta'].any():
        raise ValueError('Null witness made a change')
    return out


def request(values, select=None):
    n = len(values)
    ix = np.arange(n)
    reasons = np.column_stack([4+lo+values[:, 4+lo:4+hi].argmax(1) for lo,hi in GROUPS])
    value = values[:, list(TARGET)]+values[ix[:,None], reasons]
    if select is None:
        k = value.argmax(1)
        selected = np.column_stack((np.asarray(TARGET)[k], reasons[ix,k]))
        use = value[ix,k]>0
    else:
        k, selected, use = select
    permit = np.zeros_like(values, dtype=bool)
    permit[ix[:,None], selected] = use[:,None]
    return permit & (values>0), (k,selected,use)
