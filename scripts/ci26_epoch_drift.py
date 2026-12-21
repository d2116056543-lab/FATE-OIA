"""Diagnostic only: factor changes in top-k membership, reporting volume, and thresholds."""
import argparse
import json
from pathlib import Path
import numpy as np

from ci26_score_sources import ap, effects, measure, read


def rank_at_volume(p,counts):
    order = np.argsort(-p,axis=0,kind='stable')
    ranks = np.argsort(order,axis=0)
    result = ranks<counts
    np.testing.assert_array_equal(result.sum(0),counts)
    z = np.take_along_axis(p,order,0)
    interior = (counts>0)&(counts<len(p))
    j = np.flatnonzero(interior)
    ties = j[z[counts[j],j]==z[counts[j]-1,j]]
    return result,ties.tolist()


def diagnose(ref,run):
    old,a = read(ref)
    new,b = read(run)
    if any(not np.array_equal(a[k],b[k]) for k in ('names','y')):
        raise ValueError('Audit requires the same labels and rows')
    y = a['y']
    metrics = effects(y,a['p'],b['p'],a['tau'],b['tau'])
    grid,ties = {},{}
    for row,view in enumerate((a,b)):
        for col,vol in enumerate((a,b)):
            z,tie = rank_at_volume(view['p'],vol['b'].sum(0))
            if row==col:
                np.testing.assert_array_equal(z,view['b'])
            grid[row,col] = z
            ties[str(row)+str(col)] = tie
    def split(f):
        x,u,v,w = (f(grid[i,j]) for i,j in ((0,0),(0,1),(1,0),(1,1)))
        rank = .5*((v-x)+(w-u))
        volume = .5*((u-x)+(w-v))
        np.testing.assert_allclose(rank+volume,w-x,atol=1.e-12,rtol=0)
        return dict(delta=w-x,rank=rank,volume=volume)
    headline = split(lambda z:measure(y,z))
    detail = split(lambda z:2*(y&z).sum(0)/np.maximum(1,y.sum(0)+z.sum(0)))
    np.testing.assert_allclose(headline['delta'],metrics['delta'],atol=1.e-12,rtol=0)
    classes = []
    for j in range(25):
        def endpoint(t):
            pred = t['b'][:,j]
            pos = y[:,j]
            return dict(tau=float(t['tau'].reshape(-1,25)[0,j]),p=float(t['p'][:,j].mean()),
                        AP=ap(pos,t['p'][:,j]),predicted=int(pred.sum()),tp=int((pos&pred).sum()),
                        fp=int((~pos&pred).sum()),fn=int((pos&~pred).sum()))
        classes.append(dict(label=('A'+str(j) if j<4 else 'R'+str(j-4)),before=endpoint(a),after=endpoint(b),
                            **{k:float(v[j]) for k,v in detail.items()}))
    return dict(before=old,after=new,classes=classes,cross_boundary_ties=ties,
                rank_volume={k:v.tolist() for k,v in headline.items()},
                score_cut={k:v.tolist() for k,v in metrics.items()},
                scope='No fitted cut or model. Post-hoc test accounting: average both substitution orders. '
                      'Ranks include calibration, counts include scale and cut drift. Ties broken by original order. '
                      'These are two decompositions of the same F1 change; do not add across decompositions.')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for field in ('ref','run','dest'):
        parser.add_argument(field,type=Path)
    args = parser.parse_args()
    result = diagnose(args.ref,args.run)
    with args.dest.open('x',encoding='utf8') as f:
        json.dump(result,f,allow_nan=False,indent=2)
    for key,values in result['rank_volume'].items():
        print(key,np.round(values,6))
    print('ties',result['cross_boundary_ties'])
    for k in ('A','R'):
        for row in sorted([v for v in result['classes'] if v['label'].startswith(k)],key=lambda v:v['delta'])[:4]:
            print(row['label'],[round(row[q],5) for q in ('delta','rank','volume')])
