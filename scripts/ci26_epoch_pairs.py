"""Compare matching CI26 test rows, not best numbers collected across epochs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


KEYS = ('Act_mF1','Act_oF1','Exp_mF1','Exp_oF1')


def verify(record, data):
    y,b = data['y'],data['b']
    names = data['names'].tolist()
    if (record['n']!=4572 or len(set(names))!=4572 or y.shape!=(4572,25) or b.shape!=y.shape
            or b.dtype!=bool or y.dtype!=bool or record['selection']!='test'):
        raise ValueError('Not a complete single-frame test evaluation')
    digest = hashlib.sha256(json.dumps(names,sort_keys=True).encode()).hexdigest()
    if digest!=record['order_hash'] or not np.array_equal(b,data['p']>=data['tau']):
        raise ValueError('Wrong order or predictions')
    if not np.isfinite(data['p']).all() or not np.isfinite(data['tau']).all():
        raise ValueError('Nonfinite output')
    if record['endpoint']=='initial_with_probe':
        raise ValueError('A fixed preliminary probe is not an endpoint')
    tp,fp,fn = (y&b).sum(0),(~y&b).sum(0),(y&~b).sum(0)
    for key,x in zip(('TP','FP','FN'),(tp,fp,fn)):
        if not np.array_equal(x,record[key]):
            raise ValueError('Confusion count mismatch: '+key)
    den = 2*tp+fp+fn
    score = 2*tp/np.maximum(den,1)
    values = []
    for sl in (slice(4),slice(4,None)):
        values.extend([float(score[sl].mean()),float(2*tp[sl].sum()/max(1,den[sl].sum()))])
    np.testing.assert_allclose(values,[record[k] for k in KEYS],atol=1.e-12,rtol=0)
    np.testing.assert_allclose(score,record['per_class'],atol=1.e-12,rtol=0)
    return dict(scores=dict(zip(KEYS,values)),tag=record['tag'],endpoint=record['endpoint'],order=digest)


def compare(ref,run,allow_different=False):
    reports,tables,records = [],[],[]
    for path in (ref,run):
        record = json.loads(path.with_suffix('.json').read_bytes())
        with np.load(path.with_suffix('.npz'),allow_pickle=False) as z:
            data = {k:z[k] for k in ('y','b','p','names','tau')}
        reports.append(verify(record,data))
        tables.append(data)
        records.append(record)
    a,b = tables
    if not all(np.array_equal(a[k],b[k]) for k in ('y','names')):
        raise ValueError('Unpaired labels or order')
    matched = all(reports[0][k]==reports[1][k] for k in ('tag','endpoint'))
    if not matched and not allow_different:
        raise ValueError('Unmatched epoch or endpoint; use --different only for an explicit cross-stage contrast')
    y = a['y']
    change = a['b']!=b['b']
    fixes,harms = change & (b['b']==y),change & (b['b']!=y)
    delta = {k:reports[1]['scores'][k]-reports[0]['scores'][k] for k in KEYS}
    per = np.subtract(records[1]['per_class'],records[0]['per_class'])
    output = dict(reference=reports[0],current=reports[1],matched=matched,delta=delta)
    for label,sl,metric in [('action',slice(4),KEYS[0]),('reason',slice(4,None),KEYS[2])]:
        changes = per[sl]
        if abs(changes.mean()-delta[metric])>1.e-12:
            raise ValueError('Class deltas do not sum to the headline result')
        details = []
        for j in np.arange(25)[sl]:
            details.append(dict(label=int(j),support=int(y[:,j].sum()),delta_f1=float(per[j]),
                                fixes=int(fixes[:,j].sum()),harms=int(harms[:,j].sum()),
                                fp_change=int(records[1]['FP'][j]-records[0]['FP'][j]),
                                fn_change=int(records[1]['FN'][j]-records[0]['FN'][j])))
        output[label] = dict(fixes=int(fixes[:,sl].sum()),harms=int(harms[:,sl].sum()),
                             better=int((changes>0).sum()),worse=int((changes<0).sum()),
                             additions_fixed=int((fixes[:,sl]&y[:,sl]).sum()),
                             additions_harmed=int((harms[:,sl]&~y[:,sl]).sum()),
                             classes=sorted(details,key=lambda x:x['delta_f1']))
    return output


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('ref',type=Path)
    parser.add_argument('run',type=Path)
    parser.add_argument('dest',type=Path)
    parser.add_argument('--different',action='store_true')
    args = parser.parse_args()
    report = compare(args.ref,args.run,args.different)
    with args.dest.open('x',encoding='utf8') as fp:
        json.dump(report,fp,allow_nan=False,indent=2)
    print(report['current']['tag'],report['current']['scores'],report['delta'])
    for k in ('action','reason'):
        group = report[k]
        print(k,group['fixes'],group['harms'],group['better'],group['worse'],
              [(e['label'],round(e['delta_f1'],5)) for e in [group['classes'][0],group['classes'][-1]]])
