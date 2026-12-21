"""First-read opportunity audit by label, direction and F1 hurdle. Never selects a policy."""
import numpy as np


def hurdles(base,near,cross,permissions,raw,allowed,first,end,ref):
    # At the first read each option has at most one bit per task, and no rollback.
    valid = cross & permissions & raw['risk_support'][:,None,:]
    if any((permissions[...,sl].sum(-1)>1).any() for sl in (slice(4),slice(4,25))):
        raise ValueError('Cannot assign a one-bit gain to a multi-bit task')
    side = 1.-2.*base[:,None].float()
    pi = raw['pi']
    macro = valid & ((2*pi-ref['f'])*side>0)
    overall = valid & ((2*pi-ref['overall'])*side>=0)
    gates = dict(near=near,cross=cross.any(1),supported=valid.any(1),
                 macro=macro.any(1),overall=overall.any(1),both=(macro&overall).any(1),
                 approved=raw['approved'].any(1),granted=allowed['approved'].any(1),
                 first=base!=first,final=base!=end)
    if (raw['approved'] & ~valid).any() or (gates['first'] & ~gates['granted']).any():
        raise AssertionError('Observed first edit not covered by approved menu')
    # A zero macro gain with positive overall gain can ride on a cross-task approval.
    # Reconcile exact implemented approvals instead of assuming a strict inequality.
    gates['threshold_exception'] = gates['both'] ^ gates['approved']
    gates['blocked_only_overall'] = gates['macro'] & ~gates['both']
    gates['blocked_only_macro'] = gates['overall'] & ~gates['both']
    gates['no_class_case'] = gates['supported'] & ~gates['macro']
    return {'funnel_'+k:v for k,v in gates.items()}


def summarize(data,cut):
    base = data['orig']>=cut
    y = data['y'].astype(bool)
    if y.shape!=base.shape or y.ndim!=2 or y.shape[1]!=25:
        raise ValueError('Expected full 25-way predictions')
    masks = {k[7:]:m for k,m in data.items() if k.startswith('funnel_')}
    if any(m.shape!=y.shape or m.dtype!=np.bool_ for m in masks.values()):
        raise ValueError('Invalid funnel masks')
    masks['all'] = np.ones_like(y)
    indices = dict(action=np.arange(4),reason=np.arange(4,25),
                   rare=np.array([5,6,9,11,12,14])+4)
    out = {}
    for step,eligible in masks.items():
        values = dict(add_right=~base&y,add_wrong=~base&~y,del_right=base&~y,del_wrong=base&y)
        counts = {k:(v&eligible).sum(0) for k,v in values.items()}
        totals = {task:{k:int(v[ix].sum()) for k,v in counts.items()} for task,ix in indices.items()}
        out[step] = dict(per_label={k:v.tolist() for k,v in counts.items()},**totals)
    return dict(steps=out,scope='Unique image-label opportunities, not simultaneous edits. Cross, support, '
                'macro, overall, both, approved and granted enumerate the first menu. First and final are '
                'observed edits; final includes new second-step labels or rollback. Rare IDs are zero-based.')
