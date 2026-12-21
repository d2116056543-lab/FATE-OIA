"""Descriptive matched-volume decomposition; this module never returns a classifier."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def matched_hits(p,y,k):
    if k<0 or k>len(y) or not np.isfinite(p).all():
        raise ValueError('Invalid matched reporting volume or scores')
    if not k:
        return 0.
    line = np.partition(p,len(p)-k)[len(p)-k]
    better,tie = p>line,p==line
    return float(y[better].sum()+(k-better.sum())*y[tie].mean())


def analyze(p,y,tau,gap,split):
    if p.shape!=y.shape or p.shape!=(4572,25) or not np.isin(y,[0,1]).all():
        raise ValueError('Use full BDD-OIA labels')
    cur,old = gap['ci26'],gap['replay']
    train = split['train']['B']
    if train['count']!=16082 or split['test_count']!=4572:
        raise ValueError('Unexpected split')
    if not np.allclose(tau,cur['cut'],rtol=0,atol=1.e-8):
        raise ValueError('Different deployment thresholds')
    y = y.astype(bool)
    bit = p>=tau
    for key,count in [('TP',bit&y),('FP',bit&~y),('FN',~bit&y)]:
        if not np.array_equal(count.sum(0),cur[key]):
            raise ValueError('Unmatched reference: '+key)
    report = []
    for j in range(25):
        n = int(y[:,j].sum())
        if old['TP'][j]+old['FN'][j]!=n:
            raise ValueError('Mismatched historic prevalence')
        k = old['TP'][j]+old['FP'][j]
        matched = 2*matched_hits(p[:,j],y[:,j],k)/max(1,n+k)
        now,prev = cur['per_class'][j],old['per_class'][j]
        width = 4 if j<4 else 21
        v = np.clip(p[:,j].astype(float),1.e-12,1.-1.e-12)
        margin = np.log(v/(1-v))-np.log(tau[j]/(1.-tau[j]))
        fn = ~bit[:,j]&y[:,j]
        fp = bit[:,j]&~y[:,j]
        report.append(dict(task='action' if j<4 else 'reason',index=j if j<4 else j-4,
            train=train['positives'][j],calibration=split['train']['C']['positives'][j],test=n,
            previous_reports=k,reports=int(bit[:,j].sum()),fp=int(fp.sum()),fn=int(fn.sum()),
            fp_outside=int((fp&(margin>1.50001)).sum()),fn_outside=int((fn&(margin< -1.50001)).sum()),
            cut=float(tau[j]),previous_cut=old['cut'][j],f1=now,previous_f1=prev,matched_f1=matched,
            ap_delta=cur['ap'][j]-old['ap'][j],macro_delta=(now-prev)/width,
            matched_delta=(matched-prev)/width,volume_delta=(now-matched)/width))
    action = report[:4]
    reason = report[4:]
    def group(items):
        r = {key:sum(row[key] for row in items) for key in ('macro_delta','matched_delta','volume_delta')}
        if abs(r['macro_delta']-r['matched_delta']-r['volume_delta'])>1.e-10:
            raise ArithmeticError('Invalid decomposition')
        return dict(classes=[row['index'] for row in items],**r)
    out = dict(action=group(action),reason=group(reason))
    for name,cap in [('2pct',.02*train['count']),('400',400)]:
        out['rare_'+name] = group([row for row in reason if row['train']<cap])
        out['rest_'+name] = group([row for row in reason if row['train']>=cap])
    for kind,key in [('action','Act_mF1'),('reason','Exp_mF1')]:
        if abs(out[kind]['macro_delta']-(cur[key]-old[key]))>1.e-10:
            raise ValueError('F1 differs from historical summary')
    return dict(groups=out,labels=report,scope='Post-hoc decomposition, not an inference arm. '
        'Use expected hits for ties at the historical prediction volume. Volume and ranking effects '
        'depend on decomposition order. Not a causal statement about train schedule or loss.')


if __name__=='__main__':
    a = argparse.ArgumentParser()
    for arg in ('archive','gap','split','dest'):
        a.add_argument(arg,type=Path)
    args = a.parse_args()
    gap,split = (json.loads(path.read_bytes()) for path in (args.gap,args.split))
    with np.load(args.archive,allow_pickle=False) as v:
        if len(set(v['names']))!=4572:
            raise ValueError('Incomplete test')
        result = analyze(v['orig'],v['y'],v['tau'],gap,split)
    result['sha256'] = {f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in (args.archive,args.gap,args.split)}
    with args.dest.open('x',encoding='utf8') as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result['groups'],indent=2))
