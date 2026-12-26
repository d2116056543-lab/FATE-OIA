"""Trace any inference-time mutation to a named tensor, with first and final batch sizes."""
import torch
import ci29_dual as dual
import ci29_parent as parent


def snapshot(models):
    from fate_oia.engine.ci26_base import digest_state
    result = {}
    for name, model in models.items():
        params = dict(model.named_parameters(remove_duplicate=False))
        for key, v in model.state_dict().items():
            result[name + '.' + key] = (digest_state(v), tuple(v.shape), str(v.dtype),
                                        'parameter' if key in params else 'buffer')
    return result


def run():
    from fate_oia.engine.ci26_base import digest_state, OrderedImages
    p = parent.prepare('full')
    old = dual.restore(dual.OLD, dual.REPO)
    models = dict(head=p.net, trunk=p.backbone, legacy=old[0])
    starts = {k: digest_state(m.state_dict()) for k, m in models.items()}
    snap = snapshot(models)
    print('INITIAL', starts, 'tensors', len(snap), flush=True)
    batches = OrderedImages(p.eval_ds, p.cfg, 30, 3, parent.SEED+1)
    for i, batch in enumerate(batches.order(p.outer[:60]+p.outer[-12:])):
        rgb = batch['image'].cuda(non_blocking=True)
        dual.predict(p, old, rgb)
        current = snapshot(models)
        diff = [k for k in sorted(set(snap) | set(current)) if snap.get(k) != current.get(k)]
        print('BATCH', i, 'size', len(rgb), 'changes', len(diff), 'matches',
              {k: digest_state(m.state_dict()) == starts[k] for k, m in models.items()}, flush=True)
        print('ALIAS CHECK', dual.verify_legacy(old[0], starts['legacy']), flush=True)
        for k in diff[:12]:
            print(k, snap.get(k), current.get(k), flush=True)
        snap = current


if __name__ == '__main__':
    run()
