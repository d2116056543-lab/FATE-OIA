"""Validate resumed CI26 traces without editing training records or double-counting epochs."""
import argparse
import hashlib
import json
from pathlib import Path

from ci26_joint_progress import compare


def sha(data):
    return hashlib.sha256(data).hexdigest()


def normalized(event):
    return {k: v for k, v in event.items() if k != 'time'}


def reconcile(events, parent, manifest):
    in_child = False
    seen, records, aliases, resumes = {}, [], [], []
    pending = False
    for e in events:
        tag = e['event']
        if tag == 'numeric_repair_verified':
            if in_child or (e['parent'],e['identity'],e['update']) != (parent['parent'],manifest['identity'],6180):
                raise ValueError('Wrong numerical repair transition')
            in_child = True
        if tag == 'init':
            expected = (manifest['identity'],manifest['source']) if in_child else (parent['parent'],parent['parent_source'])
            if (e['identity'],e['source']) != expected or (e['train'],e['test'],e['steps']) != (16082,4572,537):
                raise ValueError('Invalid experiment or data contract')
            pending = e['resume']
        if tag == 'base_epoch':
            key = e['epoch']
            if e['offset'] and not pending:
                raise ValueError('Unexplained nonzero start')
            if pending:
                resumes.append([key,e['offset']])
            pending = False
            if key in seen:
                if (seen[key]['order'],seen[key]['names_hash']) != (e['order'],e['names_hash']):
                    raise ValueError('Data order changed on resume')
            seen[key] = e
        if tag in ('coverage_verified','epoch_seal'):
            key = (tag,e['epoch'])
            if key in seen:
                if seen[e['epoch']]['offset'] != 16082 or normalized(seen[key]) != normalized(e):
                    raise ValueError('Inconsistent repeated epoch seal')
                aliases.append([tag,e['epoch']])
                continue
            seen[key] = e
        records.append(e)
    if not in_child or resumes[:2] != [[12,8190],[12,16082]]:
        raise ValueError('Missing resume provenance')
    return records, aliases, resumes


def audit(root, through):
    manifest, parent = [json.loads((root/name).read_bytes()) for name in ('manifest.json','lineage.json')]
    if (parent['child'],parent['source'],parent['commit']) != (manifest['identity'],manifest['source'],manifest['commit']):
        raise ValueError('Wrong run or source')
    if not 12 <= through <= 20:
        raise ValueError('Need a completed post-repair epoch')
    data, hashes, setup = {}, {}, None
    for name in ('events.jsonl','loss_components.jsonl'):
        original = (root.parent/'joint12b_full16082'/name).read_bytes()
        raw = (root/name).read_bytes()
        # Experiment creates exactly one child init before the old journal is appended.
        body = raw
        if name == 'events.jsonl':
            header, _, body = raw.partition(b'\n')
            setup = json.loads(header)
            if ([setup[k] for k in ('event','identity','source','resume','train','test','steps')]
                    != ['init',manifest['identity'],manifest['source'],False,16082,4572,537]):
                raise ValueError('Invalid migration preamble')
        if sha(original) != parent['history'][name] or not body.startswith(original):
            raise ValueError('Changed inherited trace: '+name)
        # Logs can grow during the audit. Never ingest an incomplete final line.
        raw = raw[:raw.rfind(b'\n')+1]
        hashes[name] = sha(raw)
        data[name] = [json.loads(line) for line in body[:body.rfind(b'\n')+1].splitlines()]
    records, aliases, resumes = reconcile(data['events.jsonl'],parent,manifest)
    result = compare(records,data['loss_components.jsonl'],
                     dict(identity=parent['parent'],source=parent['parent_source']),through)
    result.update(child=manifest['identity'],commit=manifest['commit'],trace=hashes,
                  resumes=resumes, identical_end_records=aliases, migration_init=setup)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('through', type=int)
    p.add_argument('dest', type=Path)
    args = p.parse_args()
    if args.dest.resolve().parent != args.root.resolve().parent:
        raise ValueError('Report belongs outside the training run')
    result = audit(args.root,args.through)
    with args.dest.open('x',encoding='utf8') as fp:
        json.dump(result,fp,allow_nan=False,indent=2)
    print(result['resumes'],result['identical_end_records'])
