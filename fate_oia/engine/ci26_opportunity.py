"""Necessary conditions for simultaneous editing. Outcomes never inform training or inference."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml


def linked(grammar):
    actions = {v['name']:int(k) for k,v in grammar['actions'].items()}
    allowed = np.zeros((4,21),dtype=bool)
    for j,reason in grammar['reasons'].items():
        for name in reason['compatible_actions']:
            allowed[actions[name],int(j)] = True
    if not allowed.any(0).all() or not allowed.any(1).all():
        raise ValueError('Missing grammar links')
    return allowed


def bounds(p,tau,truth,allowed,beta):
    if (p.shape!=truth.shape or p.shape[1]!=25 or tau.shape!=(25,) or allowed.shape!=(4,21)
            or not ((0<=p)&(p<=1)).all() or not ((0<tau)&(tau<1)).all()):
        raise ValueError('Non-aligned table or invalid probability')
    b = p>=tau
    wrong = b!=truth
    x = np.clip(p.astype(float),1.e-12,1.-1.e-12)
    margin = np.log(x/(1.-x))-np.log(tau/(1.-tau))
    near = (np.abs(margin)<=beta+1.e-5)&(p>0)&(p<1)
    def joint(mask):
        pairs = mask[:,:4,None]&mask[:,None,4:]
        shared = pairs&allowed
        return dict(action_bits=int(mask[:,:4].sum()),reason_bits=int(mask[:,4:].sum()),
                    action_images=int(mask[:,:4].any(1).sum()),reason_images=int(mask[:,4:].any(1).sum()),
                    both_images=int(pairs.any((1,2)).sum()),linked_images=int(shared.any((1,2)).sum()),
                    linked_pairs=int(shared.sum()),linked_action_bits=int(shared.any(2).sum()),
                    linked_reason_bits=int(shared.any(1).sum()))
    def breakdown(mask):
        a,r = mask[:,:4],mask[:,4:]
        permitted = (a[:,:,None]&r[:,None,:])&allowed
        return dict(by_action=permitted.any(2).sum(0).tolist(),by_reason=permitted.any(1).sum(0).tolist(),
                    by_label=mask.sum(0).tolist())
    return dict(unrestricted=joint(wrong),within_amplitude=joint(near&wrong),
                within_amplitude_labels=breakdown(near&wrong),
                missing_positive=joint(near&wrong&truth),false_positive=joint(near&wrong&~truth))


def stages(batch,allowed,beta):
    """Count unique tag bits and same-instruction pairs, not replicated training events."""
    m = batch['margin'].astype(float)
    y = batch['truth'].astype(bool)
    delta = batch['proposal'].astype(float)
    permission = batch['permission'] & batch['legal'][...,None]
    if m.shape!=y.shape or delta.shape!=permission.shape or delta.shape[1:]!=(100,25):
        raise ValueError('Not a complete first-read menu')
    if np.any(batch['spent']) or np.any(batch['undo']) or not np.isfinite(delta).all():
        raise ValueError('Unexpected read history or invalid proposal')
    if (permission[:,:,:4].sum(-1)>1).any() or (permission[:,:,4:].sum(-1)>1).any():
        raise ValueError('Ambiguous pair')
    wrong = (m>=0)!=y
    near = np.abs(m)<=beta+1.e-5
    def shared(mask):
        return (mask[:,:,:4].any(-1)&mask[:,:,4:].any(-1)).any(1)
    def any_linked(eligible):
        return (eligible[:,:4,None]&eligible[:,None,4:]&allowed).any((1,2))
    if any(shared(permission)):
        a,r = permission[:,:,:4],permission[:,:,4:]
        if (a.any(-1)&r.any(-1)&~allowed[a.argmax(-1),r.argmax(-1)]).any():
            raise ValueError('Unauthorized association in menu')
    reverse = delta*np.where(m[:,None]>=0,-1.,1.)
    on = permission & near[:,None]
    crosses = batch['crossing'] & on
    valid = crosses & ~batch['unsupported']
    approved = batch['approved']
    if (approved&~valid).any() or (crosses & (reverse<=0)).any():
        raise ValueError('Misaligned crossing recorded')
    masks = {'nominated':on,'sign':on&(reverse>0), 'half_distance':on&(reverse>0)&(reverse>=np.abs(m[:,None])*.5),
             'cross':crosses,'supported':valid,'approved':approved,'granted':approved&batch['grant']}
    out = {'joint_wrong_near':int(any_linked(near&wrong).sum()),'joint_near':int(any_linked(near).sum())}
    for k,mask in masks.items():
        out[k+'_shared'] = int(shared(mask).sum())
        out[k+'_both_correct'] = int(shared(mask & wrong[:,None]).sum())
        for task,sl in [('action',slice(4)),('reason',slice(4,25))]:
            bits = mask[:,:,sl].any(1)
            for name,flag in [('correct',wrong),('harm',~wrong)]:
                out[k+'_'+task+'_'+name] = int((bits&flag[:,sl]).sum())
    return out


def train_report(root,allowed,beta):
    names = json.loads((root/'reader_split.json').read_bytes())['names']['route']
    rows = [json.loads(x) for x in (root/'events.jsonl').read_bytes().splitlines()]
    if not any(x['event']=='stage_summary' and x['stage']=='read1_warm' and x['epoch']==1 and
               x['images']==len(names) for x in rows):
        raise ValueError('No complete first-read route epoch')
    seen,counts = [],{}
    for f in sorted((root/'exposure/read1_warm').glob('01_*.npz')):
        if int(f.stem.split('_')[-1])!=len(seen):
            raise ValueError('Noncontiguous batches')
        with np.load(f,allow_pickle=False) as z:
            seen.extend(z['names'].tolist())
            for k,v in stages(z,allowed,beta).items():
                counts[k] = counts.get(k,0)+v
    if len(seen)!=len(set(seen)) or sorted(names)!=sorted(seen):
        raise ValueError('Route images not matched')
    return dict(images=len(seen),names_hash=hashlib.sha256(json.dumps(sorted(seen)).encode()).hexdigest(),
                counts=counts,scope='Training route opportunities. Only the final grant is online. No deployed F1.')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for key in ('table','manifest','dest'):
        parser.add_argument(key,type=Path)
    parser.add_argument('--training',action='store_true')
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_bytes())
    if args.manifest.parent.resolve() in args.dest.resolve().parents and args.training:
        raise ValueError('Keep diagnostics out of the training run')
    table_hash = hashlib.sha256(args.table.read_bytes()).hexdigest()
    if table_hash!=manifest['reader_reference']['table_sha']:
        raise ValueError('Different reference file')
    cfg = yaml.safe_load(Path(manifest['config']['base']).read_text(encoding='utf8'))
    grammar = yaml.safe_load(Path(cfg['primary']['reason_grammar']).read_text(encoding='utf8'))
    allowed = linked(grammar)
    beta_a,beta_r=manifest['config']['beta']
    beta = np.array([beta_a]*4+[beta_r]*21)
    if args.training:
        result = train_report(args.manifest.parent,allowed,beta)
        result.update(identity=manifest['identity'])
    else:
        with np.load(args.table,allow_pickle=False) as z:
            if len(z['names'])!=4572 or len(set(z['names']))!=4572:
                raise ValueError('Unexpected test set')
            p,tau,truth = z['orig'],z['tau'],z['y'].astype(bool)
        result = bounds(p,tau,truth,allowed,beta)
        result.update(scope='First-read bit upper bounds only; no support, address or approval constraints. Not a measure of faithfulness or attainable gains.')
    result.update(table=table_hash,edges=int(allowed.sum()))
    with args.dest.open('x',encoding='utf8') as fp:
        json.dump(result,fp,indent=2,allow_nan=False)
    if args.training:
        print(result['images'],{k:v for k,v in result['counts'].items() if 'both_correct' in k or 'joint_wrong' in k})
    else:
        print(result['unrestricted'],result['within_amplitude'])
