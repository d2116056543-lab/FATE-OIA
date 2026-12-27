"""Match the trained head's flags under no_grad, without changing any base weight."""
import argparse
from pathlib import Path
import torch
import ci33_null_trial as trial
from ci29_parent import check
from fate_oia.engine.ci26_base import log

original_restore = trial.restore


def same_flags(p):
    h,spec=original_restore(p)
    check(not torch.is_grad_enabled() and not h.training,'No updates allowed')
    # The original pilot evaluated a trainable head inside no_grad. Some CUDA
    # operations produced different logits when the parameter flags changed.
    h.requires_grad_(True)
    check(all(t.grad is None for t in h.parameters()),'Stale gradients')
    return h,spec


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--smoke',action='store_true')
    args=p.parse_args();trial.restore=same_flags
    if args.smoke:trial.run(**vars(args))
    else:
        args.root.mkdir(exist_ok=False)
        try:trial.run(**vars(args))
        except Exception as exc:
            log(args.root,'failed',message=str(exc)[:450]);raise
