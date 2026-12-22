"""Independently recompute all BPR F1 values and inspect the actual change decisions."""
import argparse
import json
from pathlib import Path

import numpy as np
from ci26_outcome_check import KEYS, digest, groups, measure, paired, read


def verify(root,trial,smoke=False):
    meta = json.loads(trial.with_suffix('.json').read_bytes())
    with np.load(trial.with_suffix('.npz'),allow_pickle=False) as pack:
        d = dict(pack)
    scores,base = read(root/'ci26_joint12b_base_avg04_08')
    with np.load(root/'ci26_joint12b_pilot_paired_all.npz',allow_pickle=False) as pack:
        pilot = dict(pack)
    nf,nh,n = (450,60,60) if smoke else (3600,1500,4572)
    if (meta['smoke']!=smoke or (meta['fit'],meta['hold'],meta['n'])!=(nf,nh,n) or
            meta['anchor']!=scores['sha256'] or meta['data']!=digest(trial.with_suffix('.npz')) or
            meta['reader']['paired']!=digest(root/'ci26_joint12b_pilot_paired_all.npz')):
        raise ValueError('Unverified run identity')
    for k,v in meta['inputs'].items():
        if Path(k).name!=k or digest(Path(__file__).with_name(k))!=v:
            raise ValueError('Code mismatch: '+k)
    np.testing.assert_array_equal(d['names'],base['names'][:n])
    np.testing.assert_array_equal(d['active'],pilot['spent'][:n]>0)
    split = json.loads((root/'ci26_joint12b_split_manifest.json').read_bytes())
    pool = split['train']['B']['names']
    def sources(seq):
        return {Path(v).stem.split('_')[0] for v in seq}
    fit,held = meta['fit_names'],d['held_names']
    if (len(set(fit))!=nf or len(set(held))!=nh or (set(fit)|set(held))-set(pool) or
            sources(fit)&sources(held) or (sources(fit)|sources(held))&sources(base['names'])):
        raise ValueError('Evaluation or fitting groups overlap')
    src,shared = groups(d['names'],pool)
    y,b = base['y'][:n],base['b'][:n]
    check = {k[10:]:v for k,v in d.items() if k.startswith('held_edit_')}
    arms = {k[5:]:v for k,v in d.items() if k.startswith('edit_')}
    if set(arms)!=set(meta['scores']) or set(arms)!=set(meta['check']) or set(arms)!=set(check):
        raise ValueError('Incomplete arms')
    if any(arms[k].any() for k in ('initial','one_zero','matched_zero','two_zero')):
        raise ValueError('Zero observations caused edits')
    for key in ('a','b','c'):
        j = d[key+'_labels']
        sites = d[key+'_sites']
        if not ((j[:,0]>=0)&(j[:,0]<4)&(j[:,1]>=4)&(j[:,1]<25)).all():
            raise ValueError('Invalid pair')
        cells = d[key+'_centers']
        np.testing.assert_array_equal(sites//80//5*16+(sites%80)//5,cells)
        if key!='a':
            repeated = (cells[:,:,None]==d['a_centers'][:,None]).any((1,2))
            same = (j==d['a_labels']).any(1)
            if ((repeated|same)&d[key+'_valid']).any():
                raise ValueError('Paid for the same support or the same label twice')
    eligible = d['b_valid']&d['c_valid']
    np.testing.assert_array_equal(eligible,d['eligible'])
    for key,name in [('go','value'),('preplan','pre_value')]:
        np.testing.assert_array_equal(d[key],(d[name]>.0025)&eligible)
    if int(d['go'].sum())!=meta['continued']:
        raise ValueError('Wrong continuation count')
    def permitted(code):
        return (np.arange(25)==d[code+'_labels'][:,:,None]).any(1)
    for name,change in arms.items():
        if change.shape!=y.shape or change.dtype!=bool:
            raise ValueError('Invalid decision table')
        legal = permitted('a')
        if name.startswith('matched_'):
            np.testing.assert_array_equal(change,arms['one_'+name[8:]]&d['active'][:,None])
        if name.startswith('two_') or name in ('dynamic','preplan','silent_sites','all_silent_sites','second_sham'):
            mask = d['preplan'] if name=='preplan' else d['go'] if name in ('dynamic','silent_sites','second_sham') else eligible
            legal |= mask[:,None]&permitted('c' if name.endswith('silent_sites') else 'b')
        if (change&~legal).any():
            raise ValueError('Changed an unobserved label')
        for mask,t,o,key in [(change,y,b,'scores'),(check[name],d['held_y'],d['held_old'],'check')]:
            np.testing.assert_allclose(measure(t,o^mask),[meta[key][name][k] for k in KEYS],atol=1.e-12,rtol=0)
    more = arms['two_live']^arms['one_live']
    for name,selector in [('dynamic','go'),('preplan','preplan')]:
        np.testing.assert_array_equal(arms[name],arms['one_live']|(more&d[selector][:,None]))
    ids = np.arange(n)[:,None]
    diagnostics = {}
    for code,which,edits in [('a','first',arms['one_live']),('b','second',more)]:
        labels = d[code+'_labels']
        before,after = d[which+'_pre_need'],d[which+'_post_need']
        price,step = d[which+'_price'],d[which+'_step']
        if (np.abs(step)>1.5000001).any() or (np.where(b[ids,labels],-1.,1.)*step<0).any():
            raise ValueError('Unbounded or reversed edit')
        granted = step!=0
        if ((after<=before)|(after<=price))[granted].any():
            raise ValueError('Unjustified correction')
        expected = granted if code=='a' else granted&eligible[:,None]
        np.testing.assert_array_equal(edits[ids,labels],expected)
        target = (b!=y)[ids,labels]
        for j,task in enumerate(('action','reason')):
            valid = (price[:,j]>0)&((code=='a')|eligible)
            if valid.any():
                diagnostics[which+'_'+task] = dict(available=int(valid.sum()),
                    brier=[float(((p[valid,j]-target[valid,j])**2).mean()) for p in (before,after)],
                    beneficial=int((expected[:,j]&target[:,j]).sum()),harmful=int((expected[:,j]&~target[:,j]).sum()))
    all_rows = np.ones(n,bool)
    def compare(left,right,mask=all_rows,reps=0):
        return paired(y,b^arms[right],b^arms[left],mask,src,reps)
    arms['old_policy'] = b^pilot['b'][:n]
    stats = {k:compare(k,'initial') for k in arms}
    pairs = {}
    for l,r in [('matched_live','old_policy'),('one_live','initial'),('one_live','one_legacy'),('one_live','one_pre'),
                ('one_live','one_plain'),('one_live','one_sham'),('one_live','one_alien'),('one_live','one_no_pair'),
                ('dynamic','initial'),('dynamic','one_live'),('dynamic','silent_sites'),('dynamic','second_sham'),
                ('dynamic','preplan'),('two_live','one_live'),('two_live','all_silent_sites')]:
        pairs[l+'_vs_'+r] = compare(l,r,reps=0 if smoke else 5000)
    subset = {k:compare(k,'initial',~shared) for k in ('one_live','one_pre','one_sham','two_live','dynamic')}
    changed = ((d['c_sites']!=d['b_sites']).any(1)|(d['b_labels']!=d['c_labels']).any(1))&d['go']
    return dict(n=n,fit=nf,held=nh,smoke=smoke,source_count=len(set(src)),groups_seen=int(shared.sum()),
        order=KEYS,continued=int(d['go'].sum()),preplanned=int(d['preplan'].sum()),reroutes=int(changed.sum()),
        oof_nonzero=int((d['oof_gain']!=0).sum()),diagnostics=diagnostics,arms=stats,comparisons=pairs,
        novel=subset,archive=meta['data'],scope='Frozen, test-selected, paired source resampling. Not a new primary run.')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('trial',type=Path)
    p.add_argument('--smoke',action='store_true')
    args = p.parse_args()
    result = verify(args.trial.resolve().parent,args.trial,args.smoke)
    dest = args.trial.with_name(args.trial.stem+'_verified.json')
    with dest.open('x',encoding='utf8') as f:
        json.dump(result,f,allow_nan=False,indent=2)
    for k in ('initial','old_policy','matched_live','one_live','one_pre','one_sham','one_alien','two_live','dynamic'):
        row = result['arms'][k]
        print(k,np.round(row['after'],6),row['act'],row['exp'])
