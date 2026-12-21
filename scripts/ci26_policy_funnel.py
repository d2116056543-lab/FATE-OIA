"""Trace an unmodified reader from planned evidence to actual edits. CPU only."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np


def counts(mask, side, truth):
    flags = [~side & truth, ~side & ~truth, side & ~truth, side & truth]
    return np.stack([(mask & f).sum(0) for f in flags], axis=1)


def ceiling(totals,truth,old):
    tp,fp,fn = (truth&old).sum(0),(~truth&old).sum(0),(truth&~old).sum(0)
    def score(fix,remove):
        if (fix>fn).any() or (remove>fp).any():
            raise ValueError('Exceeded the first-read opportunity set')
        hits = 2*(tp+fix)
        den = hits+fp-remove+fn-fix
        return [float(v) for s in (slice(4),slice(4,None)) for v in
                ((hits[s]/den[s].clip(1)).mean(),hits[s].sum()/max(1,den[s].sum()))]
    out = dict(initial=score(0,0))
    for k in ('planned','granted','toward','cross','approved'):
        changes = totals['read1_'+k]
        out[k] = score(changes[:,0],changes[:,2])
    return out


def partial(batch, old):
    truth = batch['y']
    side = old.copy()
    result = {}
    for i in range(2):
        def field(k):
            return batch['r%d_%s' % (i,k)]
        active = field('active')[:,None]
        planned = field('planned_permission') & active
        allowed = field('permission') & active
        proposed = allowed & (field('proposal') != 0)
        cross = proposed & ((field('margin') + field('proposal') >= 0) != side)
        approved = field('approved')
        undo = field('undo')[:,None]
        changed = field('events').any(-1)
        if (np.any(allowed & ~planned) or np.any(approved & ~cross) or
                np.any(approved & undo) or np.any((field('margin')>=0) != side)):
            raise ValueError('Unexpected permission, rounding or approval')
        expected = np.where(undo,old,side ^ approved)
        np.testing.assert_array_equal(side ^ changed,expected)
        toward = proposed & ((field('proposal')>0)!=side)
        can_reach = allowed & (abs(field('margin'))<=1.5)
        masks = dict(planned=planned,granted=allowed,proposed=proposed,within_beta=can_reach,
                     toward=toward,wrong_way=proposed&~toward,short=toward&~cross,cross=cross,
                     approved=approved,undo=undo & changed,actual=changed)
        for key,mask in masks.items():
            result['read%d_%s'%(i+1,key)] = counts(mask,side,truth)
        result['read%d_stats'%(i+1)] = np.array([active.sum(), (active & ~allowed.any(1)[:,None]).sum(),
            (active & ~changed.any(1)[:,None]).sum(),undo.sum(),
            (active[:,0] & (field('innovation_rms')>0)).sum()])
        if not i:
            committed = field('commit_one')
            if (committed & batch['r1_active']).any():
                raise ValueError('Two reads despite one-read commitment')
            one,long = field('one_gain'),field('conditional_gain')
            feasible = (long>=0).all(-1) & (long[...,::2]>0).any(-1) & field('candidate_legal')
            more = (long > one).any(-1)
            result['plan'] = np.array([committed.sum(),(active[:,0]&~committed).sum(),
                (active[:,0]&~committed&~batch['r1_active']).sum(),feasible.any(1).sum(),
                (feasible & more).any(1).sum(),(active[:,0] & (feasible & more).any(1)).sum()])
        side = expected
    np.testing.assert_array_equal(side,batch['b'])
    result['net'] = counts(old != side,old,truth)
    return result


def inspect(root, base, complete=True):
    with np.load(base,allow_pickle=False) as ref:
        names, y, p, b = (ref[k] for k in ('names','y','p','b'))
    if len(names)!=4572 or len(set(names))!=4572:
        raise ValueError('Unexpected population')
    n = 0
    totals = {}
    for i,f in enumerate(sorted((root/'audit').glob('events_*.npz'))):
        if f.name!='events_%04d.npz'%i:
            raise ValueError('Missing event batch')
        with np.load(f,allow_pickle=False) as batch:
            part = slice(n,n+len(batch['names']))
            for key,known in [('names',names),('y',y),('orig',p)]:
                np.testing.assert_array_equal(batch[key],known[part])
            for key,value in partial(batch,b[part]).items():
                totals[key] = totals.get(key,0)+value
            n = part.stop
    if not n or (complete and n!=len(names)):
        raise ValueError('Incomplete test')
    table = {k:dict(action=v[:4].sum(0).tolist(),reason=v[4:].sum(0).tolist())
             for k,v in totals.items() if v.ndim==2}
    return dict(n=n,edits=['FN recovery','FP added','FP removal','TP lost'],
                oracle_only=ceiling(totals,y[:n],b[:n]),
                plan=['commit one','left open','open but stopped','any feasible long','any feasible long better on some axis',
                      'active with any feasible long better on some axis'],
                stats=['active','no grant','no change','undo','nonzero innovation'],
                table=table,detail={k:v.tolist() for k,v in totals.items()})


def route(root):
    # Pilot and production keep the same exposure records but different split manifests.
    sys.path.insert(0,str(root.parent/'audit11r'/'fate_oia'/'engine'))
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'fate_oia/engine'))
    from ci26_gate_flow import funnel, summarize
    meta = json.loads((root/('pilot.json' if (root/'pilot.json').exists() else 'reader_split.json')).read_bytes())
    rows = meta['names']['route']
    records = [json.loads(line) for line in (root/'events.jsonl').read_text(encoding='utf8').splitlines()]
    out = {}
    for tag in ('read1_warm','read2_route'):
        entry = [r for r in records if r['event']=='stage_summary' and r['stage']==tag][-1]
        seen,totals = [],{}
        for path in sorted((root/'exposure'/tag).glob('%02d_*.npz'%entry['epoch'])):
            if int(path.stem.split('_')[-1])!=len(seen):
                raise ValueError('Missing training batch')
            with np.load(path,allow_pickle=False) as batch:
                seen.extend(batch['names'].tolist())
                for k,v in funnel(batch).items():
                    totals[k] = totals.get(k,0)+v
        if (len(seen)!=len(rows) or set(seen)!=set(rows) or len(rows)!=entry['images'] or
                totals['approval_events'].sum()!=entry['counters']['approved']):
            raise ValueError('Wrong training population or event count')
        out[tag] = dict(n=len(rows),counts=summarize(totals))
    name = 'read1_route'
    entry = [r for r in records if r['event']=='stage_summary' and r['stage']==name][-1]
    fields = ('names','paid','first_delta','delta','changed_path','immediate','preplanned','feedback','terminal','truth','margin')
    data = []
    for path in sorted((root/'exposure'/name).glob('%02d_*.npz'%entry['epoch'])):
        with np.load(path,allow_pickle=False) as z:
            data.append({k:z[k] for k in fields})
    d = {k:np.concatenate([a[k] for a in data]) for k in fields}
    if len(d['names'])!=len(rows) or set(d['names'])!=set(rows):
        raise ValueError('Mismatch in navigation training rows')
    np.testing.assert_allclose(d['preplanned']+d['feedback'],d['terminal'],atol=1.e-5,rtol=1.e-5)
    paid = d['paid']>1
    changed = d['delta']!=d['first_delta']
    before = (d['margin']>=0)[:,None] ^ (d['first_delta']!=0)
    truth = d['truth'].astype(bool)[:,None]
    if (changed & ~paid[...,None]).any():
        raise ValueError('Second step had an unpaid effect')
    row = dict(queries=int(paid.size),paid_twice=int(paid.sum()),unique_images=int(paid.any(1).sum()),
               changed_plan_feedback=d['changed_path'].sum((0,1)).tolist())
    for k,sl in [('action',slice(4)),('reason',slice(4,None))]:
        row[k]=dict(fix=int((changed & (before!=truth))[...,sl].sum()),
                    harm=int((changed & (before==truth))[...,sl].sum()),
                    unique_changed=int(changed[...,sl].any((1,2)).sum()))
    out[name]=row
    return out


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('base',type=Path)
    p.add_argument('--dest',type=Path)
    args = p.parse_args()
    obj = inspect(args.root.resolve(),args.base,args.dest is not None)
    obj['training'] = route(args.root.resolve())
    for key,row in obj['table'].items():
        print(key,row['action'],row['reason'])
    print(obj['n'],obj['detail']['read1_stats'],obj['detail']['read2_stats'])
    print('PLAN',obj['detail']['plan'],obj['training']['read1_route'])
    print('ORACLE ONLY', {k:np.round(v,6).tolist() for k,v in obj['oracle_only'].items()})
    if args.dest:
        if args.root.resolve() in args.dest.resolve().parents:
            raise ValueError('Keep reports outside the experiment')
        with args.dest.open('x',encoding='utf8') as f:
            json.dump(obj,f,indent=2,allow_nan=False)
