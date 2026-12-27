"""Independent RGB heads with a common frozen trunk, identical warmup and fixed readout."""
import argparse
import copy
from pathlib import Path
import numpy as np
from torch import nn
import ci33_dpr as study
import ci33_mjs_trial as runner
from ci29_parent import SEED, prepare, read, sha, check
from ci33_moments import grammar


def run(root, resume, smoke):
    from fate_oia.engine.ci26_base import log, atomic, digest_state, object_sha256
    from fate_oia.engine.train_ci26 import verify_space
    p = prepare('pilot')
    ref = study.old.fresh(p)['paired']
    nets = nn.ModuleDict({k: copy.deepcopy(ref) for k in study.ARMS})
    check(not set(np.array(p.groups)[p.fit]) & set(np.array(p.groups)[[*p.cal, *p.outer]]), 'Fit overlap')
    check(not set(np.array(p.groups)[p.cal]) & set(np.array(p.groups)[p.outer]), 'Calibration overlap')
    labels = np.asarray([p.ds.samples[i].action + p.ds.samples[i].reason for i in p.fit], bool)
    initial = {k: digest_state(v.state_dict()) for k, v in nets.items()}
    check(len(set(initial.values())) == 1, 'Initial drift')
    m = dict(plan=study.PLAN, seed=SEED, arms=list(nets), initial=initial, public=p.public,
             source={f.name: sha(f) for f in sorted(Path(__file__).parent.glob('*.py'))},
             split=[object_sha256(s) for s in (p.fit, p.cal, p.outer)], fit=len(p.fit), outer=len(p.outer),
             uses_test=False, feature_cache=False, task_init='fresh', tau=p.tau.tolist(),
             prior=ref['field'].prior.tolist(), groups=grammar(labels)[:2],
             parameters={k: sum(v.numel() for v in h.parameters()) for k, h in nets.items()})
    m['identity'] = object_sha256(m)
    if not smoke:
        if resume:
            check(read(root/'manifest.json') == m, 'Resume mismatch')
        else:
            atomic(root/'manifest.json', m)
        log(root, 'init', identity=m['identity'], free_mib=verify_space(root, p.opt))
    # The old runner only reads study.ARMS and study.objective in step/train.
    # Scoped adapter preserves the earlier replay source and its hashes unchanged.
    previous = runner.study
    try:
        runner.study = study
        runner.train(p, nets, root, m['identity'], resume, smoke)
    finally:
        runner.study = previous
    if smoke:
        return
    trained = {k: digest_state(v.state_dict()) for k, v in nets.items()}
    check(trained['original'] == runner.PARENT and len(set(trained.values())) == len(nets), 'Training drift')
    scores, digest = runner.evaluate(p, nets, root, m)
    check(all(trained[k] == digest_state(v.state_dict()) for k, v in nets.items()) and
          digest_state(p.backbone.state_dict()) == p.public, 'Evaluation drift')
    atomic(root/'COMPLETE.json', dict(identity=m['identity'], n=3124, steps=runner.TOTAL, exact=True,
           scores=scores, trained=trained, checkpoint=sha(root/'last.pth'), files={'pred.npz': digest,
           'gradients.json': sha(root/'gradients.json'), 'alignment.json': sha(root/'alignment.json')}))
    log(root, 'complete', scores=scores, digest=digest)


if __name__ == '__main__':
    import msvcrt
    from fate_oia.engine.ci26_base import log
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    if args.smoke:
        run(**vars(args))
    else:
        args.root.mkdir(exist_ok=args.resume)
        check(not (args.root/'COMPLETE.json').exists(), 'Completed')
        with (args.root/'lock').open('a+b') as lock:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            try:
                run(**vars(args))
            except Exception as exc:
                log(args.root, 'failed', message=str(exc)[:420])
                raise
            finally:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
