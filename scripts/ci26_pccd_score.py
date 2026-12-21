"""Source-held-out tests of conditional interaction, signed direction and actual edits."""
import numpy as np
from sklearn.metrics import roc_auc_score

from ci26_calibration_cross import direction, locked_pairs
from ci26_factor_bank import GROUPS, OWNER, TARGET
from ci26_net_gate import logit, ref, ridge, sigmoid, standardize, utility
from fate_oia.engine.ci26_base import prefix
from fate_oia.engine.ci26_deploy import metrics, NAMES
from fate_oia.engine.ci26_eval import donor_groups, paired


LABELS = np.r_[TARGET, np.arange(4, 25)]
GROUP = np.r_[np.arange(6), OWNER]
ARMS = ('live', 'wrong', 'donor', 'local', 'context', 'full', 'shuffle', 'null', 'pre')


def learn(data, fit, rows, labels):
    if labels.shape != (len(fit), 25) or np.intersect1d(fit, rows).size:
        raise ValueError('Invalid fold')
    m, z = (data[k][:, LABELS].astype(float) for k in ('m', 'z'))
    a = np.c_[np.ones(len(m)), standardize(np.c_[data['g'], data['z'][:, 4:], data['demand']], fit)]
    f, den = ref(labels[:, LABELS], m[fit]>=0)
    edits = {k:np.zeros((len(rows), len(LABELS)), bool) for k in ARMS}
    delta = {k:np.zeros_like(v, dtype=float) for k,v in edits.items()}
    for j, label in enumerate(LABELS):
        y = labels[:, label]
        pre = z[:, j]+a@logit(a[fit], y, z[fit, j], 200.)
        def record(k, d):
            legal = data['area'][rows, GROUP[j]] > 0
            d = np.where(legal, d.clip(-1.5, 1.5), 0.)
            old = m[rows, j]>=0
            new = m[rows, j]+d>=0
            p = sigmoid(pre[rows] if k == 'pre' else pre[rows]+d)
            u = utility(f[j], den[j], old, p)
            delta[k][:, j] = d
            edits[k][:, j] = (new != old) & (u>0) & (den[j]>=10)
        record('pre', pre[rows]-z[rows, j])
        for arm in ('live', 'local', 'context', 'full'):
            def obs(k):
                return data['x_'+k][:, GROUP[j]].astype(float)
            v = obs(arm)
            pred = a@ridge(a[fit], v[fit], 150.)
            scale = (v[fit]-pred[fit]).std(0).clip(.01)
            def code(x):
                return (x/scale).clip(-5, 5)
            w = logit(code(v[fit]-pred[fit]), y, pre[fit], 500.)
            record(arm, code(v[rows]-pred[rows])@w)
            if arm == 'live':
                for k in ('wrong', 'donor'):
                    record(k, code(obs(k)[rows]-pred[rows])@w)
                src = data['donor'][rows]
                record('shuffle', code(v[src]-pred[src])@w)
                record('null', code(np.zeros_like(v[rows]))@w)
    if edits['null'].any() or delta['null'].any():
        raise RuntimeError('Zero residual caused an edit')
    return edits, delta


def evaluate(data, files, seed):
    source = np.array([prefix(f) for f in files])
    fold, donor = data['fold'], data['donor']
    if np.any(source[donor] == source) or np.any(fold[donor] != fold) or len(np.unique(fold)) != 5:
        raise ValueError('Invalid donor or fold overlap')
    y = data['y'].astype(bool)
    inputs = {k:v for k, v in data.items() if k != 'y'}
    changes = {k:np.zeros((len(y), len(LABELS)), bool) for k in ARMS}
    shifts = {k:np.zeros_like(v, dtype=float) for k,v in changes.items()}
    for i in range(5):
        fit, rows = np.where(fold != i)[0], np.where(fold == i)[0]
        if set(source[rows]) & set(source[fit]):
            raise ValueError('Repeated source across folds')
        edits, values = learn(inputs, fit, rows, y[fit])
        for k in ARMS:
            changes[k][rows], shifts[k][rows] = edits[k], values[k]
    old = data['m']>=0
    m = data['m'][:, LABELS]
    k = data['chosen']
    idx = np.arange(len(k))
    partner = np.stack([abs(m[:, 6+lo:6+hi]).argmin(1)+6+lo for lo,hi in GROUPS], 1)[idx,k]
    candidates = (k, partner)
    pred = {'zero':old}
    for key in ARMS:
        b = old.copy()
        for q in candidates:
            b[idx,LABELS[q]] ^= changes[key][idx,q]
        pred[key] = b
    scores, diagnostics = {}, {}
    for key,b in pred.items():
        rec = metrics(y, b)
        for name, sl in (('act', slice(4)), ('exp', slice(4, None))):
            add = b[:,sl] & ~old[:,sl]
            drop = ~b[:,sl] & old[:,sl]
            t = y[:,sl]
            counts = np.stack([add&t, add&~t, drop&~t, drop&t]).sum(1).T
            rec[name+'_by_class'] = counts.tolist()
            rec[name] = counts.sum(0).tolist()
        scores[key] = rec
        print(key, *(round(rec[u], 6) for u in NAMES), rec['act'], rec['exp'], flush=True)
    for name, sl in (('act', slice(6)), ('exp', slice(6, None))):
        t = y[:, LABELS[sl]]
        missed = t & (m[:, sl]<0)
        error = t != (m[:,sl]>=0)
        pairs = locked_pairs(m[:,sl], source, fold)
        energy = data['energy'][:, GROUP[sl]]
        auc = [float(roc_auc_score(e, v)) if e.any() and not e.all() else None for e,v in zip(error.T,energy.T)]
        r = dict(error_auc=auc, miss_count=int(missed.sum()), arms={})
        for key,d in shifts.items():
            gap = (2*t.astype(float)-1)*d[:,sl]
            r['arms'][key] = dict(pair=direction(t, d[:,sl], pairs), mean_signed=float(gap.mean()),
                    miss_signed=float(gap[missed].mean()) if missed.any() else None,
                    corrected=int((changes[key][:,sl]&error).sum()), harmed=int((changes[key][:,sl]&~error).sum()))
        diagnostics[name] = r
    blocks = donor_groups(source, donor)
    return dict(scores=scores, diagnostics=diagnostics, intervals=paired(y,pred,blocks,2000,seed),
                blocks=len(set(blocks)), sources=len(set(source)), hist=np.bincount(k,minlength=6).tolist(),
                folds=np.bincount(fold).tolist(), area=data['area'].mean(0).tolist(),
                other_overlap=data['overlap'].mean(0).tolist(), intervention_cost=2, audit_cost=24)
