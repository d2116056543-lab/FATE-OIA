"""Count actually purchased pairs, never infer causality from agreement with train associations."""
import argparse
import json
from pathlib import Path

import numpy as np
from ci26_outcome_check import digest, read, verify


def report(y, old, labels, valid, changed, partner, links):
    i = np.flatnonzero(valid)
    a, r = labels[i].T
    if (a < 0).any() or (a >= 4).any() or (r < 4).any() or (r >= 25).any():
        raise ValueError('Unexpected action / reason pair')
    r = r - 4
    if not links[r,a].all():
        raise ValueError('Pair not eligible in legacy grammar')
    match = a == partner[r]
    turn = r >= 9
    out = {'total':len(i),'matched':int(match.sum()),'turn_reason':int(turn.sum()),
           'turn_matched':int((match & turn).sum()), 'per_reason':np.bincount(r,minlength=21).tolist(),
           'per_action':np.bincount(a,minlength=4).tolist()}
    for key, m in [('matched_edits',match),('other_edits',~match),('turn_edits',turn)]:
        ids = i[m]
        selected = np.stack([a[m],r[m]+4],axis=-1)
        idx = (ids[:,None],selected)
        need, edit = old[idx] != y[idx], changed[idx]
        out[key] = dict(n=len(ids),errors=need.sum(0).tolist(),
            fixes=(need&edit).sum(0).tolist(),harms=(~need&edit).sum(0).tolist(),
            two_edits=int(edit.all(1).sum()),both_corrected=int((need&edit).all(1).sum()))
    return out


def run(folder, trial=None):
    inputs = [folder/('ci26_joint12b_edges_e%02d_3000_1500.json'%n) for n in (4,6)]
    a, b = [json.loads(p.read_bytes()) for p in inputs]
    if a['fit'] != b['fit'] or a['links'] != b['links'] or a['train'] != b['train'] or len(a['train']) != 3000:
        raise ValueError('Association source mismatch')
    partner, links = np.asarray(a['fit']['partner']),np.asarray(a['links'],bool)
    ref, base = read(folder/'ci26_joint12b_base_avg04_08')
    pilot = folder/'ci26_joint12b_pilot_paired_all.npz'
    with np.load(pilot,allow_pickle=False) as archive:
        z = dict(archive)
    meta = json.loads(pilot.with_suffix('.json').read_bytes())
    if verify(meta,z)['endpoint'] != 'complete' or z['spent'].max() > 1:
        raise ValueError('Expected a complete single-read pilot')
    for k in ('names','y','tau'):
        np.testing.assert_array_equal(z[k],base[k])
    np.testing.assert_array_equal(z['orig'],base['p'])
    y,old = z['y'],base['b']
    def count(*args):
        return report(y,old,*args,partner,links)
    result = dict(inputs={p.name:digest(p) for p in [*inputs,pilot]},base=ref['sha256'],
        available=links[np.arange(21),partner].tolist(),
        pilot=count(z['labels'],z['pair_eligible'],old^z['b']),
        scope='Descriptive comparison only. Train-only associations do not define true spatial evidence. '
              'A pair is not required to change both tasks. Counts for the original pilot are eligible pairs only.')
    if trial is not None:
        verified = json.loads(trial.with_name(trial.stem+'_verified.json').read_bytes())
        if verified['archive'] != digest(trial.with_suffix('.npz')) or verified['n'] != len(y):
            raise ValueError('Unverified BPR archive')
        with np.load(trial.with_suffix('.npz'),allow_pickle=False) as d:
            np.testing.assert_array_equal(d['names'],z['names'])
            result['trial'] = verified['archive']
            result['first'] = count(d['a_labels'],d['a_valid'],d['edit_one_live'])
            result['continued'] = count(d['b_labels'],d['go'],d['edit_dynamic']^d['edit_one_live'])
    return result


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('dest',type=Path)
    p.add_argument('--trial',type=Path)
    args = p.parse_args()
    result = run(args.dest.parent,args.trial)
    with args.dest.open('x',encoding='utf8') as fp:
        json.dump(result,fp,indent=2,allow_nan=False)
    for k in ('pilot','first','continued'):
        if k in result:
            print(k,result[k])
