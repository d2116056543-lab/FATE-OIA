"""Offline impossibility bound, not a policy, a threshold fit, or attainable test F1."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np


def curve(tp, fp, fn, budget):
    if not len(tp) or len(tp)!=len(fp) or len(tp)!=len(fn) or min([budget,*tp,*fp,*fn])<0:
        raise ValueError('Invalid confusion counts')
    grid = np.arange(budget+1)
    best = np.zeros_like(grid,dtype=float)
    for t,p,n in zip(tp,fp,fn):
        # With k flawless edits, fixing an FN rather than an FP adds 2 to both
        # numerator and denominator. This never lowers F1, hence fix FN first.
        used = np.minimum(grid,n+p)
        x = np.minimum(used,n)
        score = 2*(t+x)/np.maximum(2*t+n+p+2*x-used,1)
        best = np.array([np.max(best[:k+1]+score[k::-1]) for k in grid])
    return best/len(tp)


def bound(metrics, caps, target=.75):
    limit = max(320,*caps.values())
    best = curve(*(metrics[k][:4] for k in ('TP','FP','FN')),limit)
    if not np.isclose(best[0],metrics['Act_mF1'],atol=1.e-12,rtol=0):
        raise ValueError('Reported action mF1 does not match counts')
    reached = np.where(best>=target)[0]
    return dict(target=target, baseline=float(best[0]),min_perfect_edits=int(reached[0]) if len(reached) else None,
                checked_budget=limit,conditions='no harm, best possible class allocation, one read, ignores collisions',
                caps={k:dict(edits=v,optimistic_upper=float(best[v])) for k,v in caps.items()})


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('finished',type=Path)
    parser.add_argument('probe',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    report = json.loads(args.finished.read_bytes())
    probe = json.loads(args.probe.read_bytes())
    if probe['identity']!=report['identity'] or not probe.get('verified_replay'):
        raise ValueError('Mismatched reference')
    caps = {k:probe['test'][k]['distinct_wrong'][0] for k in ('live_allow','live_cross','no_anchor_allow','unconditional_allow')}
    result = bound(report['baseline'],caps)
    text = json.dumps(dict(identity=report['identity'],**result),indent=2,allow_nan=False)
    with args.output.open('x',encoding='utf8') as f:
        f.write(text+'\n')
    print(text)
