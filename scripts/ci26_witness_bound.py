"""Diagnostic ceilings on paired correction eligibility, never selecting a model or cut."""
import argparse
import json
from pathlib import Path

import numpy as np
from ci26_score_sources import measure,read


def scope(y, b, near, partner, sign, allowed):
    a = np.asarray(partner)
    if len(a)!=21 or not np.isin(sign,[-1,1]).all() or (a<0).any() or (a>3).any():
        raise ValueError('Invalid signed graph')
    if not (y.shape == b.shape == near.shape and y.shape[1]==25):
        raise ValueError('Misaligned task matrix')
    error = (y!=b)&near
    # A witness is a PRESENT annotation with matching action polarity. An absent
    # annotation is never interpreted as evidence against an action.
    witness = y[:,4:] & (y[:,a] == (np.asarray(sign)>0)[None])
    dual = witness & error[:,4:] & error[:,a]
    def count(eligible):
        act = np.stack([eligible[:,a==j].any(1) for j in range(4)],1)
        fix = np.concatenate([act,eligible],1) & error
        if (fix & (y==b)).any():
            raise AssertionError('Cannot damage a correct prediction')
        return dict(images=int(fix.any(1).sum()),action=fix[:,:4].sum(0).tolist(),
                    reason=int(fix[:,4:].sum()),score=measure(y,b^fix).tolist())
    return dict(base=measure(y,b).tolist(),errors=(y!=b).sum(0).tolist(),near=error.sum(0).tolist(),
                legacy_dual=count(dual & np.asarray(allowed)[None]),dual=count(dual),
                independent=count(witness),already_right=count(witness & b[:,4:]))


def run(source, edges, dest):
    ref = json.loads(edges.read_bytes())
    estimate = ref['fit']
    if estimate['n']!=3000:
        raise ValueError('Use the training-only assignment')
    reports = {}
    for src in source:
        meta,t = read(src)
        p,tau = t['p'].astype(float),t['tau'].astype(float)
        def z(x):
            return np.log(x.clip(1e-12,1))-np.log((1-x).clip(1e-12,1))
        margin = z(p)-z(tau)
        if not np.array_equal(margin>=0,t['b']):
            raise ValueError('Boundary mismatch')
        row = dict(input=meta)
        for k in (1.5,3.,np.inf):
            # A downward edit must actually cross below the threshold, not tie it.
            reach = (margin>=-k)&(margin<k)&(p>0)&(p<1)
            result = scope(t['y'],t['b'],reach,estimate['partner'],estimate['sign'],ref['report']['coverage']['allowed'])
            row[str(k)] = result
            if k==1.5:
                for name in ('legacy_dual','dual','already_right','independent'):
                    q = result[name]
                    print(meta['tag'],name,q['action'],q['reason'],np.round(q['score'],6))
        reports[str(src)] = row
    with dest.open('x',encoding='utf8') as stream:
        json.dump(dict(reports=reports,fit=estimate,edges=str(edges),
                  scope='Oracle diagnostic. Uses test truth for error counts only. No fit, model selection or tuning. '
                  'Generous bound: ignores cost and number of purchases; independent counts do not require '
                  'the other decision to change. Only considers positively annotated reasons. '
                  'A bound on this particular mechanism, not on the achievable model accuracy.'),stream,indent=2,allow_nan=False)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('edges',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('source',nargs='+',type=Path)
    run(**vars(p.parse_args()))
