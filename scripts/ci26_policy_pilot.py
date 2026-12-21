"""Early full-path diagnostic on a sealed joint base, never an official continuation."""
import argparse
import json
from pathlib import Path
import shutil

import torch

from ci26_transport import snapshot
from fate_oia.engine.ci26_base import (OrderedImages, atomic, digest_state, file_sha256,
                                      loader, log, object_sha256, prefix, replay, seed_all)
from fate_oia.engine.ci26_eval import evaluate
from fate_oia.engine.ci26_joint import transfer
from fate_oia.engine.ci26_learn import order, reader_splits
from fate_oia.engine.ci26_replay import verify_origin, verify_replay
from fate_oia.engine.train_ci26 import (Experiment, build_policy, frozen_fingerprint,
                                       get_best, shuffled, source_id)


class Pilot(Experiment):
    """Use the production loss, optimizer, support, and trace writer at preflight scale."""
    def __init__(self, root, origin, meta, cfg, ds, splits, test, identity, batch):
        self.root, self.base_dir = root.resolve(), origin.resolve()
        self.latest = self.root/'checkpoint_latest.pth'
        self.smoke, self.reference = True, None
        self.cfg, self.ds, self.opt, self.seed = cfg, ds, meta['config'], meta['seed']
        self.identity, self.batch = identity, batch
        self.splits = reader_splits(ds, splits, self.opt['repair'])
        for role, size in [('proposal',450),('approval',450),('route',600)]:
            self.splits[role] = shuffled(self.splits[role], self.seed)[:size]
        self.sources = {k:i for i,k in enumerate(sorted(set(prefix(r.file_name) for r in ds.samples)))}
        self.train_ld = OrderedImages(ds,cfg,batch,0,self.seed)
        # The intermediate scores are plumbing checks only. The last stage has one
        # epoch, so no choice of model can depend on the small intermediate table.
        self.test_ld = loader(test,list(range(15)),cfg,15,0,self.seed)


def run(origin, reference, root, batch, resume=False):
    origin, reference, root = (p.resolve() for p in (origin, reference, root))
    if root.parent != origin.parent or root in (origin, reference) or (root/'RESULT.json').exists():
        raise ValueError('Use an independent diagnostic directory')
    if root.exists() != resume or shutil.disk_usage(root.parent).free < 2500*2**20:
        raise ValueError('Check the resume flag and available disk space')
    torch.cuda.set_per_process_memory_fraction(.28)
    tag = 'base_avg04_08'
    before = reference/'test'/(tag+'.npz')
    old = json.loads(before.with_suffix('.json').read_bytes())
    meta, sha, cfg, ds, splits, model, dep = snapshot(origin,tag)
    verify_origin(meta,meta['split_sha'],meta['seed'],meta['config']['public_sha256'])
    if (meta['source'] != source_id() or meta['identity'] != json.loads((reference/'manifest.json').read_bytes())['identity']
            or old['endpoint']!='initial' or old['read_hist']!=[4572,0,0] or old['calibration']!=dep['hash']
            or file_sha256(before)!='845eb23475d04ce3dff17be869723064bdea7d583fba790db4c913283415767d'
            or sha!='06bda0e27b6a2d2e63d476ef766f8534c55202806353ac49056b429dbe639cbe'):
        raise ValueError('Expected the already audited joint12b source, weights and table')
    test = replay.make_dataset(cfg,'test')
    if len(test)!=4572 or test.missing_image or test.missing_reason:
        raise ValueError('Incomplete evaluation data')
    identity = object_sha256([meta['identity'],sha,file_sha256(__file__),file_sha256(before),batch])
    exp = Pilot(root,origin,meta,cfg,ds,splits,test,identity,batch)
    seed_all(exp.seed+2600)
    policy = build_policy(model.foundation.predicate_head.names,cfg,exp.opt).cuda()
    transferred = transfer(model.foundation.trunk.acquisition,policy)
    frozen = frozen_fingerprint(model)
    names = {r:[ds.samples[i].file_name for i in exp.splits[r]] for r in ('proposal','route','approval','C')}
    plan = list(order(exp.opt))
    if len(plan)!=9 or plan[-1]!=(0,'route') or len(set(sum(names.values(),[])))!=sum(map(len,names.values())):
        raise ValueError('Unexpected pilot schedule or repeated example')
    if not resume:
        root.mkdir()
        atomic(root/'pilot.json',dict(identity=identity,base=sha,origin=meta['identity'],frozen=frozen,
               initial=file_sha256(before),transfer=transferred,names=names,batch=batch,plan=plan,
               scope='Frozen primary trained on all 16082 images; limited reader training, not a fresh full run. '
                     '15-row intermediate test diagnostics are not performance estimates. One terminal checkpoint.'))
    elif json.loads((root/'pilot.json').read_bytes())['identity'] != identity:
        raise ValueError('Changed diagnostic identity')
    exp.verify_zero(model,policy,dep)
    if not (root/'read1_route_COMPLETE.json').exists():
        ck = get_best(root,exp.latest,identity) if exp.latest.exists() else None
        exp.heads(model,policy,dep,ck)
    for t, stage in plan:
        name = 'read%d_%s'%(t+1,stage)
        record = json.loads((root/(name+'_COMPLETE.json')).read_bytes())
        if record['identity']!=identity or record['base']!=frozen:
            raise ValueError('Changed source during stage '+name)
    best = get_best(root,'best_complete.pth',identity)
    if best['base_sha'] != sha or best['decoder'] != dep['hash'] or best['score']['tag']!='read1_route_01':
        raise ValueError('Invalid policy selection')
    policy.load_state_dict(best['policy'],strict=True)
    policy.eval().requires_grad_(False)
    log(root,'diagnostic_ready',identity=identity,transferred=transferred,policy=digest_state(policy.state_dict()))
    full = loader(test,list(range(4572)),cfg,15,0,exp.seed)
    result = evaluate(model,policy,dep,full,root,'paired_all',audit=True)
    n = verify_replay(before,root/'test/paired_all.npz',4572)
    if frozen_fingerprint(model)!=frozen or result['n']!=n or result['endpoint']!='complete':
        raise ValueError('Primary, endpoint or test coverage changed')
    atomic(root/'RESULT.json',dict(identity=identity,base=sha,reference=file_sha256(before),score=result,
           initial=old,policy=digest_state(policy.state_dict()),scope='Reduced reader diagnostic only. '
           'Exact same initial predictions and all 4572 test images. Not the official trained endpoint.'))
    log(root,'pilot_verified',rows=n,reads=result['read_hist'],delta=result['controls']['delta'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for arg in ('origin','reference','root'):
        parser.add_argument(arg,type=Path)
    parser.add_argument('--batch',type=int,default=15,choices=(6,10,15))
    parser.add_argument('--resume',action='store_true')
    run(**vars(parser.parse_args()))
