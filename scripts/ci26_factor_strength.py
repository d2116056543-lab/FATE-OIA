"""Independent reader checkpoints for strength tests; no cached image representations."""
from pathlib import Path
import argparse
import random
import torch

from ci26_factor_bank import Factors
from ci26_factor_trial import fit
from ci26_transport import snapshot
from fate_oia.engine.ci26_base import atomic,digest_state,file_sha256,prefix,task_state
from fate_oia.engine.ci26_learn import reader_splits


def allocation(ds,splits,meta,n,hold,approve):
    roles = reader_splits(ds,splits,meta['config']['repair'])
    rng = random.Random(meta['seed']+481)
    ids = {tag:rng.sample(roles[tag],size) for tag,size in
           [('proposal',n),('route',hold),('approval',approve)]}
    names = {k:[ds.samples[i].file_name for i in v] for k,v in ids.items()}
    groups = [set(map(prefix,v)) for v in names.values()]
    groups.append({prefix(ds.samples[i].file_name) for i in roles['C']})
    if len(set.union(*groups))!=sum(map(len,groups)):
        raise ValueError('Overlapping supervision roles')
    return ids,names


def run(root,folder,tag,train_n,hold,approve,batch,passes):
    if (folder.exists() or root.resolve() in folder.resolve().parents or min(train_n,hold,approve,passes)<1
            or batch<2 or 30%batch or train_n%30 or hold%batch or approve%batch):
        raise ValueError('Expected fresh checkpoint directory and complete batches')
    meta,sha,cfg,ds,splits,net,dep = snapshot(root,tag)
    before = digest_state(task_state(net))
    ids,names = allocation(ds,splits,meta,train_n,hold,approve)
    folder.mkdir()
    seed = meta['seed']
    torch.manual_seed(seed+314)
    banks = torch.nn.ModuleDict(dict(typed=Factors().cuda()))
    inputs = [Path(__file__),*(Path(__file__).with_name('ci26_'+k+'.py') for k in
              ('factor_trial','factor_bank','transport','locus_trial','combo_score'))]
    info = dict(identity=meta['identity'],base=sha,tag=tag,calibration=dep['hash'],seed=seed,
        batch=batch,initial=digest_state(banks['typed'].state_dict()),names=names,
        inputs={p.name:file_sha256(p) for p in inputs},
        note='Train-only side readers. Same fitting rows per pass, new order and conditional donors. '
             'Each pass restarts AdamW, not reader weights. No features or test images stored.')
    atomic(folder/'manifest.json',info)
    for ep in range(passes):
        epoch_seed = seed + 997*ep
        seq = random.Random(epoch_seed).sample(ids['proposal'],train_n) if ep else ids['proposal']
        trace = fit(banks,net,dep,ds,cfg,seq,batch,epoch_seed,1)
        if digest_state(task_state(net))!=before:
            raise RuntimeError('Primary changed')
        state = banks['typed'].state_dict()
        output = folder/('reader_%02d.pth'%(ep+1))
        torch.save(dict(model=state,digest=digest_state(state),base=sha,epoch=ep+1),output)
        atomic(output.with_suffix('.json'),dict(trace=trace,sha=file_sha256(output),seed=epoch_seed))
        print('READER',ep+1,trace[0]['typed'],flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('folder',type=Path)
    p.add_argument('tag')
    for k,n in (('train_n',3000),('hold',1500),('approve',3000),('batch',6),('passes',3)):
        p.add_argument('--'+k,type=int,default=n)
    run(**vars(p.parse_args()))
