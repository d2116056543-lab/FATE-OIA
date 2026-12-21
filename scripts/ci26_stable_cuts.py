"""Fixed three-epoch trailing median of train-derived cutoffs, separate from official selection."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from ci26_score_sources import read, measure, source_ci


def predict(p,thresholds):
    if len(thresholds)!=3 or p.ndim!=2 or p.shape[1]!=25:
        raise ValueError('Exactly three full cutoff vectors are required')
    mat = np.stack([t.reshape(25) for t in thresholds])
    if not np.isfinite(mat).all() or np.any((mat<=0)|(mat>=1)):
        raise ValueError('Invalid cutoffs')
    med = np.median(mat,axis=0)
    a = p>=med
    np.testing.assert_array_equal(a,(p[None]>=mat[:,None]).sum(0)>=2)
    return a,med


def run(stem,end,dest):
    if end<3 or dest.exists():
        raise ValueError('Invalid end or existing destination')
    sources = [read(Path('%s_%02d'%(stem,i))) for i in range(end-2,end+1)]
    info,data = zip(*sources)
    if [m['tag'] for m in info]!=['base_%02d'%i for i in range(end-2,end+1)]:
        raise ValueError('Do not mix averages, probes or other endpoints into the online window')
    if any(not np.array_equal(a[k],data[-1][k]) for a in data for k in ('names','y')):
        raise ValueError('Sample mismatch')
    d = data[-1]
    b,tau = predict(d['p'],[a['tau'] for a in data])
    y,old = d['y'],d['b']
    groups = [Path(s).stem.split('_')[0] for s in d['names']]
    rows = {}
    for key,sl in [('both',slice(None)),('action_only',slice(4)),('reason_only',slice(4,None))]:
        pred = old.copy()
        pred[:,sl] = b[:,sl]
        rows[key] = dict(metrics=measure(y,pred).tolist(),delta=(measure(y,pred)-measure(y,old)).tolist(),
                         corrected=((pred!=old)&(pred==y)).sum(0).tolist(),harmed=((pred!=old)&(pred!=y)).sum(0).tolist())
    out = dict(inputs=info,original=measure(y,old).tolist(),proposed=tau.tolist(),arms=rows,
               paired975=source_ci(y,old,b,groups,5000,5678).tolist(),
               code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               scope='All 4572 test images, internal development only. Epochs 3-8 retrospective, 9+ locked '
                     'after epoch 8. Median of current and two previous train-fitted cutoffs. Same current '
                     'probabilities throughout. No access to test labels for prediction. Not a retrieval gain.')
    with dest.open('x',encoding='utf8') as f:
        json.dump(out,f,allow_nan=False,indent=2)
    print(end,'median',np.round(rows['both']['metrics'],6),'delta',np.round(rows['both']['delta'],6))
    print('paired',np.round(out['paired975'],6))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stem')
    p.add_argument('end',type=int)
    p.add_argument('dest',type=Path)
    run(**vars(p.parse_args()))
