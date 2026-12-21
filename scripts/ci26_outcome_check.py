"""Independently check sparse policy outputs, paired source groups and signed edits."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from ci26_epoch_pairs import KEYS, verify
from ci26_gate_check import digest
from ci26_score_sources import measure, read, source_ci

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'fate_oia/engine'))
from ci26_prefix import groups
from ci26_pair_gap import effect


def edits(y, a, b):
    add, drop = ~a & b, a & ~b
    table = np.stack((add&y, add&~y, drop&~y, drop&y)).sum(1).T
    return dict(act=table[:4].sum(0).tolist(),exp=table[4:].sum(0).tolist(),by_class=table.tolist())


def paired(y, a, b, mask, src, reps):
    t, old, new = y[mask],a[mask],b[mask]
    before, after = measure(t,old), measure(t,new)
    out = dict(n=len(t),sources=len(set(src[mask])),before=before.tolist(),after=after.tolist(),
               delta=(after-before).tolist(), **edits(t,old,new))
    if reps:
        out['interval975'] = source_ci(t,old,new,src[mask],reps,24251).tolist()
    return out


def selection(meta, data, base, src):
    fit = meta['fit_names']
    if (len(fit)!=3600 or len(set(fit))!=3600 or meta['smoke'] or meta['test_rows']!=4572 or
            {Path(k).stem.split('_')[0] for k in fit} & set(src)):
        raise ValueError('Invalid training population for the additional gate')
    for name,sha in meta['inputs'].items():
        if Path(name).name!=name or digest(Path(__file__).with_name(name))!=sha:
            raise ValueError('Code mismatch: '+name)
    changes = {k[5:]:data[k] for k in data if k.startswith('edit_')}
    if set(changes)!=set(meta['scores']) or changes['zero'].any() or changes['null'].any():
        raise ValueError('Incomplete controls')
    expected = {'live','mirror','original','no_private','no_grammar','alien','wrong','null'}
    if set(changes)!={'pre','zero'}|{op+k for k in expected for op in ('','post_','decisive_','prior_veto_')}:
        raise ValueError('Missing nomination or veto')
    for key, change in changes.items():
        if change.dtype!=bool or change.shape!=base['y'].shape or any((s.sum(1)>1).any() for s in (change[:,:4],change[:,4:])):
            raise ValueError('Excess or malformed grant')
        for op in ('post_','decisive_','prior_veto_'):
            if key.startswith(op):
                grant = changes[key[len(op):]]
                if (change & ~grant).any() or (change[:,:4]!=grant[:,:4]).any():
                    raise ValueError('Veto introduced a new edit')
    np.testing.assert_array_equal(changes['live'],data['raw_grant'])
    old,y = base['b'],base['y']
    model = meta['model']
    f = np.asarray(model['f'])
    side = old[:,4:]
    threshold = np.where(side,np.minimum(f,model['overall']),np.maximum(f,model['overall']))*.5
    np.testing.assert_allclose(data['boundary'],threshold,atol=1.e-12,rtol=0.)
    def approve(p):
        if p.shape!=side.shape or not np.isfinite(p).all() or (p<0).any() or (p>1).any():
            raise ValueError('Invalid gate probabilities')
        return np.where(side,p<threshold,p>threshold)
    valid, prior = approve(data['p']),approve(data['q'])
    for key, allow in [('post_live',valid),('decisive_live',valid&~prior),('prior_veto_live',prior)]:
        np.testing.assert_array_equal(changes[key][:,4:],changes['live'][:,4:]&allow)
    risk = {}
    for k in ('live','post_live','decisive_live','prior_veto_live'):
        for name,mask in [('added',~side),('removed',side)]:
            offered = changes[k][:,4:] & mask
            truth = y[:,4:][offered]
            p = data['p'][offered]
            raw = data['raw_risk'][offered]
            risk[k+'_'+name] = dict(n=len(truth),positives=int(truth.sum()),
                                      predicted=float(p.mean()) if len(p) else None,
                                      observed=float(truth.mean()) if len(p) else None,
                                      raw_brier=float(((raw-truth)**2).mean()) if len(p) else None,
                                      brier=float(((p-truth)**2).mean()) if len(p) else None)
    return {k:old^b for k,b in changes.items()},risk


def pilot(meta, data, base):
    if verify(meta,data)['endpoint']!='complete' or meta['tag']!='paired_all':
        raise ValueError('Not the pilot endpoint')
    for key in ('tau','y','orig'):
        np.testing.assert_array_equal(data[key],base[key])
    spent = data['spent']
    np.testing.assert_array_equal(np.bincount(spent,minlength=3),meta['read_hist'])
    np.testing.assert_array_equal(data['p'][spent==0],data['orig'][spent==0])
    pred = {k[4:]:data[k]>=base['tau'] for k in data if k.startswith('arm_')}
    for k in ('live','one','zero','no_content','no_feedback','preplanned','wrong_content','static',
              'full_locked','full_remove','fixed_replacement','rerouted_replacement','joint_approval'):
        if k not in pred or not np.isfinite(data['arm_'+k]).all():
            raise ValueError('Missing control '+k)
    np.testing.assert_array_equal(pred['live'],data['b'])
    np.testing.assert_array_equal(pred['zero'],base['b'])
    np.testing.assert_array_equal(pred['no_content'],base['b'])
    for t in (0,1):
        np.testing.assert_array_equal(data['r%d_active'%t],spent>t)
    for k in ('preplanned','no_feedback','wrong_content','joint_approval'):
        np.testing.assert_array_equal(data['cost_'+k],spent)
    pair = data['pair_eligible']
    index = data['labels'][pair]
    if not len(index) or not ((index[:,0]>=0)&(index[:,0]<4)&(index[:,1]>=4)&(index[:,1]<25)).all():
        raise ValueError('Missing or malformed cross-task proposal')
    def take(k):
        return np.take_along_axis(data[k][pair],index,axis=1)
    np.testing.assert_array_equal(take('r0_approved').all(1),data['pair_accepted'][pair])
    paired_content = effect(take('y'),take('orig'),data['pair_actual'][pair].astype(float),
                            data['pair_control'][pair].astype(float),data['tau'][index],
                            data['pair_granted'][pair],take('r0_approved'))
    active = dict(read_hist=meta['read_hist'],pair_candidates=int(pair.sum()),
                  paired_content=paired_content,
                  pairs_granted=int((pair & data['pair_granted']).sum()),
                  pairs_accepted=int((pair & data['pair_accepted']).sum()),declared=int(data['declared'].sum()),
                  first_approved=data['r0_approved'].sum(0).tolist(),second_approved=data['r1_approved'].sum(0).tolist(),
                  only_navigation=[int(data['r%d_navigation'%t].sum()) for t in (0,1)],
                  rerouted_second=int(((spent==2)&(data['actual_second']!=data['replacement_next'])).sum()))
    for field, test in [('corrected',data['b']==base['y']),('harmed',data['b']!=base['y'])]:
        np.testing.assert_array_equal(((pred['live']!=pred['zero'])&test).sum(0),meta[field])
    return pred,active


def run(split,reference,trial,reps):
    cfg = json.loads(split.read_bytes())
    record, base = read(reference)
    train = cfg['train']['B']['names']
    ids, related = groups(base['names'].tolist(),train)
    if (len(train)!=16082 or len(set(ids[related]))!=cfg['official_prefix_overlap'] or
            record['order']!=cfg['test_names_hash']):
        raise ValueError('Wrong train/test population')
    meta = json.loads(trial.with_suffix('.json').read_bytes())
    arc = trial.with_suffix('.npz')
    is_gate = 'fit_names' in meta
    with np.load(arc,allow_pickle=False) as data:
        np.testing.assert_array_equal(base['names'],data['names'])
        if is_gate:
            if (meta['decisions']!=digest(arc) or meta['initial']!=record['sha256'] or
                    not set(meta['fit_names']).issubset(train)):
                raise ValueError('Changed table or fit rows')
            pred,diagnostics = selection(meta,data,base,ids)
        else:
            pred,diagnostics = pilot(meta,data,base)
    y,old = base['y'],base['b']
    masks = dict(all=np.ones_like(related),shared=related,novel=~related)
    out = dict(archive=digest(arc),reference=record,selection_gate=is_gate,diagnostics=diagnostics,
               order=KEYS, edits=['recover FN','add FP','remove FP','lose TP'],arms={},comparisons={},
               scope='All 4572 internal test rows. Paired intervals by prefix, conditional on fitted models; '
                     'not adjusted for experiments or checkpoint selection. No threshold or test fitting.')
    for k,bits in pred.items():
        result = {g:paired(y,old,bits,mask,ids,0) for g,mask in masks.items()}
        a = result['all']
        if is_gate:
            np.testing.assert_allclose(a['after'],[meta['scores'][k][name] for name in KEYS],rtol=0,atol=1.e-12)
        if k in ('live','zero','one','no_feedback','wrong_content','preplanned','static','pre','alien',
                 'post_live','decisive_live','prior_veto_live','post_alien','post_wrong'):
            print(k,np.round(a['after'],6),a['act'],a['exp'])
        out['arms'][k] = result
    pairs = [('live','zero')]
    if is_gate:
        pairs += [('post_live',k) for k in ('zero','pre','live','post_alien','post_wrong','prior_veto_live')]
        pairs.append(('decisive_live','zero'))
    else:
        pairs += [('live',k) for k in ('one','preplanned','wrong_content','no_feedback','joint_approval')]
    for a,b in pairs:
        value = paired(y,pred[b],pred[a],masks['all'],ids,reps)
        out['comparisons'][a+'_minus_'+b] = value
        print(a,b,np.round(value['interval975'],6))
    return out


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for arg in ('split','reference','trial','dest'):
        parser.add_argument(arg,type=Path)
    args = parser.parse_args()
    out = run(args.split,args.reference,args.trial,5000)
    with args.dest.open('x',encoding='utf8') as f:
        json.dump(out,f,indent=2,allow_nan=False)
