"""Fixed pilot: finite menu upper bounds, not a policy fitted on evaluation labels."""
import argparse
import json
from pathlib import Path

import numpy as np

from ci26_outcome_check import KEYS, digest, groups, paired, read, verify
from ci26_score_sources import measure


def ceiling(truth, old, choices):
    # This relaxation may pick a different operator per bit and veto any harm.
    # It dominates every deployable combination of the recorded binary writes.
    fixes = np.logical_or.reduce([b != old for b in choices]) & (truth != old)
    perfect = old ^ fixes
    assert not ((old == truth) & (perfect != truth)).any()
    return dict(oracle_only=measure(truth,perfect).tolist(),
                fixable=fixes.sum(0).tolist(),rows=int(fixes.any(1).sum()),
                action=int(fixes[:,:4].sum()),reason=int(fixes[:,4:].sum()))


def run(split, reference, pilot, reps=5000):
    cfg = json.loads(split.read_bytes())
    rec,z = read(reference)
    meta = json.loads(pilot.with_suffix('.json').read_bytes())
    path = pilot.with_suffix('.npz')
    operators = ('live','layer','cross','mean','unconditional','no_anchor','compressed',
                 'no_explicit_hint','sensitivity','static','risk_only','diverse','joint_approval')
    with np.load(path,allow_pickle=False) as d:
        if (verify(meta,d)['endpoint']!='complete' or meta['order_hash']!=cfg['test_names_hash'] or
                meta['calibration']!=json.loads(reference.with_suffix('.json').read_bytes())['calibration']):
            raise ValueError('Mismatched population or calibration')
        for k in ('names','y','orig','tau'):
            np.testing.assert_array_equal(z[k],d[k])
        if (d['spent']>1).any():
            raise ValueError('Not the single-read pilot')
        pred = {'zero':z['b']}
        for k in operators:
            np.testing.assert_array_equal(d['cost_'+k],d['spent'])
            pred[k] = d['arm_'+k] >= z['tau']
            np.testing.assert_array_equal(pred[k][d['spent']==0],z['b'][d['spent']==0])
        inactive = d['spent']==0
    src,_ = groups(z['names'].tolist(),cfg['train']['B']['names'])
    rows = np.ones(len(src),dtype=bool)
    bounds = {}
    for name, subset in [('as_selected',['live']),('switch_operator',['live','layer','cross']),
                         ('also_mean',['live','layer','cross','mean']),('all_recorded_controls',operators)]:
        bounds[name] = dict(choices=list(subset),**ceiling(z['y'],z['b'],[pred[k] for k in subset]))
    results = {}
    for new,old in [('live','no_explicit_hint'),('live','unconditional'),('live','compressed'),
                    ('layer','zero'),('layer','live'),('cross','live'),('layer','cross'),
                    ('sensitivity','live'),('joint_approval','live')]:
        a = paired(z['y'],pred[old],pred[new],rows,src,reps)
        results[new+'_minus_'+old] = a
        print(new,old,np.round(a['delta'],6),np.round(a['interval975'],6))
    for k,v in bounds.items():
        print('ORACLE ONLY',k,v['action'],v['reason'],np.round(v['oracle_only'],6))
    return dict(order=KEYS,reference=rec,sha256=digest(path),active=int((~inactive).sum()),
                scope='Post-hoc, fixed recorded outputs and payment counts only. Per-bit oracle is not deployable. '
                      'Marginal paired intervals by source conditional on this pilot, not corrected for selection.',
                bounds=bounds,contrasts=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('split','reference','pilot','output'):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    result = run(args.split,args.reference,args.pilot)
    with args.output.open('x',encoding='utf8') as fp:
        json.dump(result,fp,indent=2,allow_nan=False)
