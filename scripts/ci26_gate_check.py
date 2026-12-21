"""Reconcile every scored decision with its signed counts, and bound rejection-only fixes."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def counts(row):
    c = np.array([row[k] for k in ('TP','FP','FN')])
    if c.shape!=(3,25) or c.dtype.kind not in 'iu' or np.any(c<0):
        raise ValueError('Bad confusion matrix')
    return c


def scores(c):
    tp,fp,fn = c
    den = 2*tp+fp+fn
    return [float((2*tp/np.maximum(1,den)).mean()),float(2*tp.sum()/max(1,den.sum()))]


def reconcile(base,row,label):
    task,sl = ('Act',slice(4)) if label=='act' else ('Exp',slice(4,None))
    c = counts(base)[:,sl]
    d = np.asarray(row[label+'_by_class'])
    if d.shape!=(c.shape[1],4) or (d<0).any() or not np.array_equal(d.sum(0),row[label]):
        raise ValueError('Edit count mismatch')
    add,bad,drop,lost = d.T
    t,p,n = c
    if (add>n).any() or (drop>p).any() or (lost>t).any():
        raise ValueError('Unavailable original class count')
    after = np.array([t+add-lost,p+bad-drop,n-add+lost])
    np.testing.assert_array_equal(after,counts(row)[:,sl])
    actual = scores(after)
    np.testing.assert_allclose(actual,[row[task+'_mF1'],row[task+'_oF1']],atol=1.e-12,rtol=0)
    upper = scores(np.array([t+add,p-drop,n-add]))
    return dict(actual=actual,correct=int((add+drop).sum()),harmed=int((lost+bad).sum()),
                reject_all_harms=upper,macro_gain_if_perfect_rejection=upper[0]-scores(c)[0])


def verify(path,ref_path):
    raw = json.loads(path.read_bytes())
    ref = json.loads(ref_path.read_bytes())
    meta = raw.get('manifest',raw)
    for k in ('identity','base','calibration','tag'):
        if meta[k]!=ref[k]:
            raise ValueError('Reference mismatch: '+k)
    for info in (meta,raw):
        for name,expected in info['inputs'].items():
            if digest(Path(__file__).with_name(name))!=expected:
                raise ValueError('Code fingerprint mismatch: '+name)
    roles = meta['names']
    if (roles['proposal']!=ref['train'] or roles['route']!=ref['hold'] or
            [len(roles[k]) for k in ('proposal','approval','route')]!=[3000,3000,1500]):
        raise ValueError('The reference and probe do not use the same rows')
    groups = [{Path(name).stem.split('_')[0] for name in names} for names in roles.values()]
    if (sum(map(len,groups))!=len(set.union(*groups)) or
            any(len(names)!=len(set(names)) for names in roles.values())):
        raise ValueError('Source or image overlap')
    out = {}
    for k,result in raw['results'].items():
        baseline = result['scores']['zero']
        np.testing.assert_array_equal(counts(baseline),counts(ref['report']['typed']['scores']['zero']))
        if k=='ep1':
            np.testing.assert_array_equal(counts(result['scores']['original_raw']),counts(ref['report']['typed']['scores']['live']))
        for arm in ('original','centered','net'):
            route = result['routes'][arm]
            if sum(route['count'])+route['stop']!=len(roles['route']):
                raise ValueError('Lost route')
        out[k] = {}
        for arm,row in result['scores'].items():
            stats = {name:reconcile(baseline,row,name) for name in ('act','exp')}
            if arm!='zero':
                bought = len(roles['route'])-result['routes'][arm.split('_')[0]]['stop']
                if max(q['correct']+q['harmed'] for q in stats.values())>bought:
                    raise ValueError('Changes exceed requested observations')
            out[k][arm] = stats
        for task in ('act','exp'):
            r = out[k]['net_live'][task]
            print(k,task,'correct/harm',r['correct'],r['harmed'],'actual/perfect-filter',
                  round(r['actual'][0],6),round(r['reject_all_harms'][0],6))
    return dict(input=digest(path),paired_reference=digest(ref_path),source_counts=dict(zip(roles,map(len,groups))),
                results=out,scope='Same approved proposals, remove all harmful flips using truth. '
                'Not a deployable score or a bound on a different proposal, selector or threshold.')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for k in ('report','reference','dest'):
        parser.add_argument(k,type=Path)
    args = parser.parse_args()
    result = verify(args.report,args.reference)
    with args.dest.open('x',encoding='utf8') as f:
        json.dump(result,f,indent=2,allow_nan=False)
