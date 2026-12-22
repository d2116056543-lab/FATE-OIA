"""One-shot, gate-checked migration of the interrupted joint12b run. No training here."""
import argparse
import json
import math
import shutil
from pathlib import Path

from scripts.ci26_reproduce_gradient import repair_scope
from fate_oia.engine.train_ci26 import (Experiment, atomic, digest_state, file_sha256,
                                        get_best, log, object_sha256, shuffled, source_id)

PARENT = 'ace0fb1b1a44b03d074e323fe5058d99773feb517a11c4dcd2b5c728aca7e6ac'
CHECKPOINT = '80a19580ffa66750447a4e31a0f0d1481ea2887bd9311f8b5da558f2afb3a39e'
BEST = '06bda0e27b6a2d2e63d476ef766f8534c55202806353ac49056b429dbe639cbe'
COMMIT = '48d18f24e444d7911df472f14a4e9d38c86c3be8'


def check_replay(evidence, failure, changed):
    rows = [json.loads(s) for s in evidence.read_bytes().splitlines()]
    failed = [json.loads(s) for s in failure.read_bytes().splitlines()]
    samples = {r['start']:r['names'] for r in rows if 'start' in r}
    prior = {r['start']:r['names'] for r in failed if 'start' in r}
    if (rows[0]['actual_source']!=source_id() or rows[0]['changed']!=changed or
            rows[0]['checkpoint']!=CHECKPOINT or rows[-1]!={'verified':8,'checkpoint':CHECKPOINT} or
            failed[0]['checkpoint']!=CHECKPOINT or failed[-1]['failed']!=6184 or
            not any(x.get('nonfinite_at_start')==6184 and x['p']==[1.] for x in failed) or
            sorted(prior)!=list(range(6181,6185)) or any(samples[i]!=prior[i] for i in prior)):
        raise ValueError('Wrong evidence or different failing minibatch')
    seen = [r['finite'] for r in rows if 'finite' in r and math.isfinite(r['loss']) and
            math.isfinite(r['gradient']) and all(map(math.isfinite,r['groups'].values()))]
    if seen!=list(range(6181,6189)) or sorted(samples)!=seen:
        raise ValueError('Incomplete recheck')
    return sum((samples[i] for i in seen),[])


def checked_copy(src,dst):
    if dst.exists():
        raise FileExistsError(dst)
    shutil.copyfile(src,dst)
    sha = file_sha256(src)
    if sha!=file_sha256(dst):
        raise ValueError('History copy mismatch')
    return sha


def migrate(work,dest):
    src = work/'joint12b_full16082'
    if dest.parent!=work or dest.exists() or dest.name!='joint12s_full16082':
        raise ValueError('Only a fresh sibling continuation is allowed')
    parent = json.loads((src/'manifest.json').read_bytes())
    if (parent['identity']!=PARENT or parent['source']!='44499d61efa8ca4ac3fce022f359567d0cdf62d9afdd2f5c27918c905fbacbeb'
            or file_sha256(src/'checkpoint_latest.pth')!=CHECKPOINT or file_sha256(src/'best_base.pth')!=BEST
            or (src/'BASE_COMPLETE.json').exists()):
        raise ValueError('Unexpected run, parent checkpoint, or best model')
    changed = repair_scope(work/'audit11r',parent['source'])
    proof = work/'joint12s_replay6180.jsonl'
    failure = work/'joint12b_saturation6180.jsonl'
    names = check_replay(proof,failure,changed)
    latest = get_best(src,'checkpoint_latest.pth',PARENT)
    best = get_best(src,'best_base.pth',PARENT)
    if ([latest[k] for k in ('stage','epoch','offset','update')]!=['base',12,8190,6180]
            or best['score']['joint']!=latest['best'] or not latest['avg']
            or set(latest['training'])!={'task','optimizer','rng','memory','slots'}):
        raise ValueError('Invalid continuation state')
    gate = work/'gate_joint12s.json'
    args = argparse.Namespace(root=dest,speed=work/'bench/speed.json',gate=gate,seed_index=0,
             commit=COMMIT,base_epochs=20,joint_evidence=True,implicit_spatial=True,repair=True,
             comparator=False,reserve=False,residual=False,reader_base=None,smoke=False,resume=False)
    # Experiment repeats the unmodified smoke, hardware, source and config checks.
    run = Experiment(args)
    child = json.loads((dest/'manifest.json').read_bytes())
    ignore = {'pid','source','identity','commit','command'}
    if any(child.get(k)!=parent.get(k) for k in (set(child)|set(parent))-ignore) or run.identity==PARENT:
        raise ValueError('Unexpected change to training protocol')
    for file in ('split_manifest.json','reader_split.json'):
        if file_sha256(src/file)!=file_sha256(dest/file):
            raise ValueError('Split identity changed')
    order = shuffled(run.train_ids,run.seed+12)
    expected = [run.ds.samples[i].file_name for i in order]
    if names!=expected[8190:8190+8*30] or 11*run.steps_per_epoch+8190//30!=latest['update']:
        raise ValueError('Sample order shifted')
    events = [json.loads(line) for line in (src/'events.jsonl').read_bytes().splitlines()]
    coverage = [r['epoch'] for r in events if r['event']=='coverage_verified' and r['images']==r['unique']==16082]
    if (coverage!=list(range(1,12)) or len([r for r in events if r['event']=='test'])!=12 or
            max(r.get('update',0) for r in events)>6180 or not any(r['event']=='base_epoch' and
            r['epoch']==12 and r['names_hash']==object_sha256(expected) for r in events)):
        raise ValueError('Incomplete or uncommitted history')
    (dest/'test').mkdir()
    history = {p.name:checked_copy(p,dest/'test'/p.name) for p in (src/'test').iterdir() if p.is_file()}
    history['loss_components.jsonl'] = checked_copy(src/'loss_components.jsonl',dest/'loss_components.jsonl')
    history['events.jsonl'] = file_sha256(src/'events.jsonl')
    with (dest/'events.jsonl').open('ab') as output:
        output.write((src/'events.jsonl').read_bytes())
    data = dict(parent=PARENT,parent_root=str(src),parent_source=parent['source'],parent_commit=parent['commit'],
        checkpoint=CHECKPOINT,best=BEST,child=run.identity,source=run.source,commit=COMMIT,changed=changed,
        replay=file_sha256(proof),failure=file_sha256(failure),gate=file_sha256(gate),history=history,
        update=6180,epoch=12,offset=8190,child_state={},migration_script=file_sha256(__file__),
        reason='Joint training only: bypass inverse sigmoid of FP32-saturated primary probabilities.')
    for name,state in [('best_base.pth',best),('checkpoint_latest.pth',latest)]:
        state = dict(state,identity=run.identity)
        atomic(dest/name,state)
        reread = get_best(dest,name,run.identity)
        if digest_state(reread)!=digest_state(state):
            raise ValueError('Non-identity checkpoint content changed')
        data['child_state'][name] = dict(file=file_sha256(dest/name),
                inherited=digest_state({k:v for k,v in state.items() if k!='identity'}))
    if file_sha256(src/'checkpoint_latest.pth')!=CHECKPOINT or file_sha256(src/'best_base.pth')!=BEST:
        raise RuntimeError('Parent changed during migration')
    atomic(dest/'lineage.json',data)
    log(dest,'numeric_repair_verified',parent=PARENT,identity=run.identity,update=6180,
        inherited_epochs=coverage,proof=file_sha256(dest/'lineage.json'),next_batch=names[:30])


if __name__=='__main__':
    base = Path.cwd().parent
    migrate(base,base/'joint12s_full16082')
