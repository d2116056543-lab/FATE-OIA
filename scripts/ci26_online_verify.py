"""Read-only verification of a completed online run, writing a separate audit folder."""
import argparse
import json
from pathlib import Path

import numpy as np


def verify_rows(ref, candidate):
    for key in ('names', 'y', 'b', 'spent', 'tau', 'orig', 'p'):
        if not np.array_equal(ref[key], candidate[key]):
            raise ValueError('Per-image replay mismatch: ' + key)
    y, scores, base, cuts = (ref[k] for k in ('y', 'p', 'orig', 'tau'))
    if len(set(ref['names'])) != 4572 or y.shape != (4572, 25):
        raise ValueError('Incomplete test row set')
    if not (np.isfinite(scores).all() and np.isfinite(base).all() and np.isfinite(cuts).all()):
        raise ValueError('Nonfinite predictions')
    if not np.array_equal(scores >= cuts, ref['b']):
        raise ValueError('Saved probabilities and decisions disagree')
    spent = ref['spent']
    if not np.isin(spent, [0, 1, 2]).all() or not np.array_equal(scores[spent==0], base[spent==0]):
        raise ValueError('Illegal read count or change without reading')
    return np.bincount(spent, minlength=3).tolist()


def step_ledger(data):
    true, cuts = data['y'], data['tau']
    stages = [data['orig'] >= cuts, data['arm_one'] >= cuts, data['p'] >= cuts]
    report = {}
    for step, (before, after) in enumerate(zip(stages, stages[1:]), 1):
        edit = before != after
        if edit[data['spent'] < step].any():
            raise ValueError('Edit observed without execution at step %d' % step)
        report[str(step)] = {}
        for task, sl in [('Act', slice(4)), ('Exp', slice(4, 25))]:
            fixed = (edit & (after == true))[:, sl]
            broken = (edit & (after != true))[:, sl]
            report[str(step)][task] = dict(fixed=int(fixed.sum()), broken=int(broken.sum()),
                                           edited_images=int(edit[:, sl].any(1).sum()))
    return report


def main():
    from fate_oia.engine.ci26_base import atomic, file_sha256, loader, seed_all
    from fate_oia.engine.ci26_bench import setup
    from fate_oia.engine.ci26_eval import evaluate
    from fate_oia.engine.ci26_infer import restore, infer
    from fate_oia.engine.train_ci26 import source_id

    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    run, out = args.run.resolve(), args.out.resolve()
    if run == out or run in out.parents or out.exists():
        raise ValueError('Use a new, separate audit folder')
    manifest = json.loads((run/'manifest.json').read_bytes())
    done = json.loads((run/'COMPLETE.json').read_bytes())
    score = done['score']
    if (manifest['source'] != source_id() or manifest['identity'] != done['identity']
            or manifest['smoke'] or (manifest['train'], manifest['test']) != (16082, 4572)
            or manifest['feature_cache'] or manifest['selection'] != 'test'
            or score['epoch'] != done['selection']['best_epoch'] or score['epoch'] < 2
            or score['tag'] != 'epoch_%02d' % score['epoch']):
        raise ValueError('Source, protocol or selected checkpoint mismatch')
    package = run/'deployment.pth'
    digest = file_sha256(package)
    selected = run/'test'/(score['tag']+'.npz')
    with np.load(selected) as ref, np.load(run/'test/best_replay.npz') as replay:
        if verify_rows(ref, replay) != score['read_hist']:
            raise ValueError('Read count mismatch')
    opt, cfg = manifest['config'], manifest['training_config']
    _, _, test, _, _ = setup(opt)
    seed_all(manifest['seed'])
    deployed = restore(package)
    model, policy, dep = deployed
    if not policy.navigation_ready.item() or dep['hash'] != score['calibration']:
        raise ValueError('Exported calibration or navigation state drifted')
    ld = loader(test, list(range(4572)), cfg, manifest['batch'], 2, manifest['seed'], persistent=True)
    images = next(iter(ld))['image'].cuda()
    trial = infer(deployed, images)
    with np.load(selected) as ref:
        for key, other in [('p', 'p'), ('reads', 'spent'), ('b', 'b')]:
            if not np.array_equal(trial[key].cpu().numpy(), ref[other][:len(images)]):
                raise ValueError('Label-free deployment mismatch: ' + key)
    del trial, images
    out.mkdir(parents=True)
    print('POST_SELECTION_AUDIT', score['tag'], digest, flush=True)
    audit = evaluate(model, policy, dep, ld, out, 'audit_best', audit=True)
    for key in ('TP', 'FP', 'FN', 'order_hash', 'read_hist', 'calibration'):
        if audit[key] != score[key]:
            raise ValueError('Selected model metrics drifted: ' + key)
    with np.load(selected) as ref, np.load(out/'test/audit_best.npz') as actual:
        verify_rows(ref, actual)
        ledger = step_ledger(actual)
    if digest != file_sha256(package):
        raise ValueError('Deployment changed during audit')
    proof = dict(identity=done['identity'], epoch=score['epoch'], sha256=digest,
                 label_free_replay_rows=manifest['batch'], exact_test_replay_rows=4572,
                 read_hist=score['read_hist'], ledger=ledger, controls=audit['controls'],
                 macro_target=score['Act_mF1'] >= .75 and score['Exp_mF1'] >= .42,
                 test_selected=True)
    atomic(out/'verification.json', proof)
    print('VERIFIED', json.dumps(proof, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
