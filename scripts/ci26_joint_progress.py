"""Reconcile logged joint-reader probes, legacy interventions and actual endpoints."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean


def read(path):
    data = path.read_bytes()
    return [json.loads(line) for line in data.splitlines()],hashlib.sha256(data).hexdigest()


def compare(events,losses,manifest,through):
    init = events[0]
    if any(init[k]!=manifest[k] for k in ('identity','source')) or init['steps']!=537:
        raise ValueError('Wrong manifest or optimizer plan')
    limit = through*537
    def up(records):
        x = [e for e in records if e['update']<=limit]
        if len({e['update'] for e in x})!=len(x):
            raise ValueError('Replayed data require explicit reconciliation')
        return {e['update']:e for e in x}
    updates = up([e for e in events if e['event']=='base_update'])
    loss = up(losses)
    required = {i for i in range(1,limit+1) if i<=2 or i%10==0 or i%537==0}
    if set(updates)!=required or set(loss)!=required:
        raise ValueError('Incomplete trace')
    for i in required:
        if any(updates[i][k]!=loss[i][k] for k in ('loss','epoch','joint','schedule','named_coverage')):
            raise ValueError('Trace mismatch')
    cf = up([e for e in events if e['event']=='cf'])
    rows = []
    def by_epoch(epoch):
        start = (epoch-1)*537
        audits = [e for e in events if e['event']=='coverage_verified' and e['epoch']==epoch]
        if len(audits)!=1 or [audits[0][k] for k in ('images','unique','updates')]!=[16082,16082,537]:
            raise ValueError('Coverage failure')
        samples = [v for i,v in updates.items() if start<i<=start+537]
        joint = [v['joint'] for v in samples]
        score = [e for e in events if e['event']=='test' and e['tag']=='base_%02d'%epoch]
        if len(score)!=1 or score[0]['read_hist']!=[4572,0,0] or score[0]['endpoint']!='initial':
            raise ValueError('Missing or non-initial endpoint')
        out = dict(epoch=epoch,logged=len(samples),coverage=audits[0],test=score[0],
                   joint_weight=mean(v['weight'] for v in joint),named=mean(v['named_coverage'] for v in samples))
        for step in ('r1','r2'):
            def col(key):
                return [v[step+'_'+key] for v in joint]
            out[step] = {k:mean(col(k)) for k in ('act_gain','exp_gain','act_move','exp_move','writer','rank','predict')}
            out[step]['win_rate'] = sum(col('wins'))/sum(col('pairs'))
        cases = [x for i,v in cf.items() if start<i<=start+537 for x in v['cases']]
        out['cf_cases'] = len(cases)
        for x in cases:
            if abs(x['selected_minus_control']-(x['selected_drop']-x['control_drop']))>1.e-5:
                raise ValueError('Counterfactual sign mismatch')
        def effect(batch):
            if not batch:
                return dict(n=0)
            result = dict(n=len(batch),n_images=len(set(x['file_name'] for x in batch)))
            for k in ('control','wrong_probe','wrong_action'):
                gap = [x['selected_drop']-x[k+'_drop'] for x in batch]
                result[k] = dict(mean=mean(gap),win=mean(x>0 for x in gap))
            return result
        out['cf'] = dict(all=effect(cases),by_action=[effect([x for x in cases if x['action_id']==j]) for j in range(4)],
                        by_target=[effect([x for x in cases if x['attempt']['target']==j]) for j in range(2)])
        return out
    for epoch in range(1,through+1):
        v = by_epoch(epoch)
        rows.append(v)
        print(epoch,v['logged'],*[round(v[k]['win_rate'],4) for k in ('r1','r2')],
              'named',round(v['named'],4),'legacy CF',v['cf_cases'],
              [round(v['cf']['all'][k]['mean'],5) for k in ('control','wrong_probe','wrong_action')] if v['cf_cases'] else [])
    return dict(identity=init['identity'],rows=rows,paths=updates[1]['joint']['paths'],
                scope='Logged batches only, not dense train averages. Paired ranking is a within-batch mean ratio. '
                      'Legacy action-only interventions are not the new reader or its final path decomposition.')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for name in ('events','losses','manifest','dest'):
        p.add_argument(name,type=Path)
    p.add_argument('through',type=int)
    args = p.parse_args()
    events,he = read(args.events)
    losses,hl = read(args.losses)
    result = compare(events,losses,json.loads(args.manifest.read_bytes()),args.through)
    result['inputs'] = dict(events=he,losses=hl,manifest=hashlib.sha256(args.manifest.read_bytes()).hexdigest())
    with args.dest.open('x',encoding='utf8') as f:
        json.dump(result,f,indent=2,allow_nan=False)
