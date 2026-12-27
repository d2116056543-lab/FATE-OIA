"""Reuse the exact paired RGB replay contract with a different measurement family."""
import argparse
from pathlib import Path
import ci33_null_trial as trial
from ci33_null_exact import same_flags
import ci33_spatial as spatial
from fate_oia.engine.ci26_base import log


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--smoke',action='store_true')
    args=p.parse_args();trial.restore=same_flags;trial.method=spatial
    if args.smoke:trial.run(**vars(args))
    else:
        args.root.mkdir(exist_ok=False)
        try:trial.run(**vars(args))
        except Exception as exc:
            log(args.root,'failed',message=str(exc)[:450]);raise
