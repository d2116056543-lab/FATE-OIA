"""Independent validation for a frozen stop intervention and an OOF conditional writer."""
import argparse
import json
from pathlib import Path

import numpy as np

from ci26_outcome_check import KEYS, digest, groups, paired, read
from ci26_epoch_pairs import verify


def load(stem):
    meta = json.loads(stem.with_suffix('.json').read_bytes())
    with np.load(stem.with_suffix('.npz'),allow_pickle=False) as z:
        return meta,dict(z)


def replay_gate(d,change,b,y):
    eligible = d['eligible']
    granted = change['innov']
    if np.any(eligible & ~granted):
        raise AssertionError('Unselected slot entered approval')
    p = d['calibrated']
    raw = d['raw']
    if any(not np.isfinite(v).all() or (v<0).any() or (v>1).any() for v in (p,raw)):
        raise ValueError('Invalid calibration tables')
    allowed = np.where(b,p<.5*np.minimum(d['f'],d['g']),p>.5*np.maximum(d['f'],d['g']))
    # Exact equality at the micro boundary is admissible if macro gain is strictly positive.
    allowed |= np.where(b,p<.5*d['f'],p>.5*d['f']) & (p==.5*d['g'])
    np.testing.assert_array_equal(change['cal_innov'],eligible&allowed)
    np.testing.assert_allclose(raw,np.exp(-np.logaddexp(0.,-d['pre']-d['delta'])),rtol=0.,atol=1.e-10)
    if (np.abs(d['delta'])>1.5000001).any() or not (d['delta'][granted]!=0).all():
        raise ValueError('Invalid bounded write')
    stats = {}
    for task,sl in (('action',slice(4)),('reason',slice(4,None))):
        for name,side in [('all',np.ones_like(b)),('add',~b),('drop',b)]:
            mask = (eligible&side)[:,sl]
            obs = y[:,sl][mask]
            row = dict(n=len(obs),positive=int(obs.sum()))
            if len(obs):
                row.update({k:float(((v[:,sl][mask]-obs)**2).mean()) for k,v in [('raw',raw),('post',p)]})
            stats[task+'_'+name]=row
    return stats


def run(split,reference,pilot,trial,reps):
    src = json.loads(split.read_bytes())
    ref,base = read(reference)
    pol,oldpol = load(pilot)
    verify(pol,oldpol)
    parent = json.loads(trial.with_suffix('.json').read_bytes())
    stem = trial.with_name(trial.name+'_challenge')
    meta,d = load(stem)
    if (meta['smoke'] or meta['n']!=4572 or meta['fit_n']!=3600 or parent['smoke'] or
            meta['reference']!=ref['sha256'] or meta['parent']!=digest(trial.with_suffix('.json')) or
            meta['decisions']!=digest(stem.with_suffix('.npz')) or meta['pilot']['paired']!=digest(pilot.with_suffix('.npz'))
            or parent['base']!=meta['base'] or parent['identity']!=meta['identity']):
        raise ValueError('Input identity mismatch')
    for name,h in meta['code'].items():
        if Path(name).name!=name or digest(Path(__file__).with_name(name))!=h:
            raise ValueError('Changed implementation '+name)
    np.testing.assert_array_equal(base['names'],d['names'])
    for k in ('names','y','tau','orig'):
        np.testing.assert_array_equal(oldpol[k],base[k])
    ids,related = groups(base['names'].tolist(),src['train']['B']['names'])
    if set(ids) & {Path(n).stem.split('_')[0] for n in parent['fit_names']}:
        raise ValueError('Held-out prefix leakage into writer')
    b,y = base['b'],base['y']
    change = {k[5:]:v for k,v in d.items() if k.startswith('edit_')}
    cost = {k[5:]:v for k,v in d.items() if k.startswith('cost_')}
    if set(meta['scores'])!=set(change) or change['null'].any() or change['cal_null'].any():
        raise ValueError('Control mismatch')
    np.testing.assert_array_equal(change['policy'],oldpol['b']^b)
    np.testing.assert_array_equal(cost['policy'],oldpol['spent'])
    active = oldpol['spent']>0
    np.testing.assert_array_equal(active,d['first_active'])
    np.testing.assert_array_equal(d['second_ok'] & ~d['commit'],oldpol['spent']==2)
    if (d['reroute']&~active).any():
        raise ValueError('Unpaid reroute')
    out = dict(n=len(y),source_count=len(set(ids)),order=KEYS,edits=['recover FN','add FP','remove FP','lose TP'],
               reroutes=int(d['reroute'].sum()),cost={},pairs={},arms={},sha=meta['decisions'],
               gate=replay_gate(d,change,b,y),
               scope='Conditional on the fixed pilot and selected snapshot. Source-paired intervals, not blind testing.')
    for k,v in change.items():
        if v.shape!=b.shape or v.dtype!=bool:
            raise ValueError('Invalid decision table '+k)
        if k in cost:
            wanted = active.astype(int)
            if k=='policy':
                wanted = oldpol['spent']
            elif k=='open':
                wanted += d['second_ok']
            elif k.startswith('force'):
                wanted *= 2
            np.testing.assert_array_equal(cost[k],wanted)
            if v[~active].any():
                raise ValueError('Changed the unobserved prefix')
            out['cost'][k]=np.bincount(wanted,minlength=3).tolist()
        else:
            if any((u.sum(1)>1).any() for u in (v[:,:4],v[:,4:])) or (k.startswith('cal_') and (v&~change[k[4:]]).any()):
                raise ValueError('Exceeded sparse write budget')
        row = {s:paired(y,b,b^v,mask,ids,0) for s,mask in [('all',np.ones_like(active)),('novel',~related),('shared',related)]}
        a = row['all']
        np.testing.assert_allclose(a['after'],[meta['scores'][k][name] for name in KEYS],rtol=0,atol=1.e-12)
        out['arms'][k]=row
        print(k,np.round(a['after'],6),a['act'],a['exp'])
    _,other = load(trial)
    for k in ('pre','live','post_live'):
        change[k] = other['edit_'+k]
    change['zero'] = np.zeros_like(b)
    for left,right in [('open','policy'),('force','prefix'),('late_only','prefix'),('force_late_second','force'),
                       ('force','force_no_history'),('force','force_silent_locked'),('force','force_silent'),
                       ('innov','zero'),('innov','live'),('innov','no_action'),('innov','no_hint'),('innov','shuffled'),
                       ('innov','wrong'),('innov','alien_locked'),('cal_innov','innov'),('cal_innov','zero'),
                       ('cal_innov','post_live'),('cal_innov','pre')]:
        value = paired(y,b^change[right],b^change[left],np.ones_like(active),ids,reps)
        out['pairs'][left+'_minus_'+right]=value
    return out


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('split','reference','pilot','trial','dest'):
        p.add_argument(k,type=Path)
    args = p.parse_args()
    report = run(args.split,args.reference,args.pilot,args.trial,5000)
    with args.dest.open('x',encoding='utf8') as f:
        json.dump(report,f,indent=2,allow_nan=False)
