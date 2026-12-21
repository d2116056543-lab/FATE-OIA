"""Reconcile recorded reader-stage decisions, without fitting or touching any checkpoint."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def funnel(batch):
    valid = batch['legal'][...,None]
    side = batch['margin'] >= 0
    wrong = side != batch['truth'].astype(bool)
    crossed = batch['crossing'] & valid
    possible = crossed & ~batch['unsupported']
    accepted = batch['approved'] & valid
    vetoed = batch['rejected_risk'] & valid
    reverted = batch['undo'][...,None] & valid
    if (accepted & ~possible).any() or (accepted & ~batch['permission']).any():
        raise ValueError('Approval without authorized supported crossing')
    if (accepted & reverted).any():
        raise ValueError('Undo and write overlapped')
    # Whole-step rollback can change labels without a new authorized proposal.
    if ((possible != (accepted | vetoed)) & ~reverted).any():
        raise ValueError('Incomplete accounting of supported crossings')
    granted = accepted & batch['grant']
    trial = dict(cross=crossed,support=possible,approval=accepted,online_grant=granted)
    out = {}
    for tag,mask in trial.items():
        bits = mask.any(1)
        for direction,include in [('add',~side),('remove',side)]:
            for label,m in [('correct',wrong),('harm',~wrong)]:
                out[tag+'_'+direction+'_'+label] = (bits & include & m).sum(0)
        out[tag+'_events'] = mask.sum((0,1))
        for name,mm in [('shared',mask),('shared_correct',mask & wrong[:,None])]:
            paired = mm[:,:,:4].any(-1) & mm[:,:,4:].any(-1)
            out[tag+'_'+name] = np.array([paired.sum(),paired.any(1).sum()])
    out['undo_events'] = np.array([reverted.sum()])
    return out


def summarize(totals):
    result = {}
    for name,sl in [('action',slice(4)),('reason',slice(4,25))]:
        prior = None
        rows = {}
        for tag in ('cross','support','approval','online_grant'):
            row = {k[len(tag)+1:]:int(v[sl].sum()) for k,v in totals.items()
                   if k.startswith(tag+'_') and len(v)==25}
            row['correct'] = row['add_correct']+row['remove_correct']
            row['harm'] = row['add_harm']+row['remove_harm']
            if prior is not None:
                row['lost_correct'] = prior['correct']-row['correct']
                row['prevented_harm'] = prior['harm']-row['harm']
                if min(row['lost_correct'],row['prevented_harm']) < 0:
                    raise ValueError('Funnel was not nested')
            prior = rows[tag] = row
        result[name] = rows
    return result


def inspect(root, stage, epoch):
    completed = [e for e in map(json.loads,(root/'events.jsonl').read_text(encoding='utf8').splitlines())
                 if e['event']=='stage_summary' and e['stage']==stage and e['epoch']==epoch]
    if not completed:
        raise ValueError('Only completed stage epochs can be analyzed')
    record = completed[-1]
    totals,names = {},[]
    for f in sorted((root/'exposure'/stage).glob('%02d_*.npz'%epoch)):
        if int(f.stem.split('_')[-1])!=len(names):
            raise ValueError('Skipped batch')
        with np.load(f,allow_pickle=False) as z:
            names.extend(z['names'].tolist())
            for k,v in funnel(z).items():
                totals[k] = totals.get(k,0)+v
    readers = json.loads((root/'reader_split.json').read_bytes())
    if len(names)!=record['images'] or len(set(names))!=len(names) or set(names)!=set(readers['names']['route']):
        raise ValueError('Unverified route split')
    if int(totals['approval_events'].sum())!=record['counters']['approved']:
        raise ValueError('Stage approval counter mismatch')
    result = dict(stage=stage,epoch=epoch,rows=len(names),counts=summarize(totals),
                  raw={k:v.tolist() for k,v in totals.items()},
                  scope='training route rows; fixed proposal and approval; online grants; not deployable scores')
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('stage',choices=('read1_warm','read2_route'))
    parser.add_argument('epoch',type=int)
    parser.add_argument('dest',type=Path)
    args = parser.parse_args()
    if args.root.resolve() in args.dest.resolve().parents:
        raise ValueError('Keep reports outside the training run')
    result = inspect(args.root,args.stage,args.epoch)
    with args.dest.open('x',encoding='utf8') as handle:
        json.dump(result,handle,indent=2,allow_nan=False)
    print('FLOW',result['rows'],result['counts'],flush=True)
