"""Single locked development-test transfer. No optimizer, old model changes or test-time tuning."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn


@torch.no_grad()
def run(root, source, lock):
    from fate_oia.engine.ci26_base import (OrderedImages, atomic, digest_state, file_sha256, load,
        log, make_base, object_sha256, seed_all, truth)
    from fate_oia.engine.ci27_data import data
    from fate_oia.engine.ci27_replay import atomic_npz
    from fate_oia.engine.train_ci26 import source_id, check_batch_names
    parent = Path('../ci28_fcrd01')
    stage = Path('../ci28_stage02/stage.npz')
    m = json.loads((parent/'manifest.json').read_bytes())
    end = json.loads((parent/'COMPLETE.json').read_bytes())
    if not (len(lock)==64 and all(c in '0123456789abcdef' for c in lock) and
            file_sha256(source)==m['script'] and m['identity']==end['identity'] and not end['test'] and
            file_sha256(parent/'last.pth')==end['checkpoint'] and end['steps']==1556 and source_id()==m['source'] and
            file_sha256(stage)=='ad5fb0f5bd2f818d66652b841244b17a20bc7dbb41de215b9ca08b236769ca69'):
        raise ValueError('Unverified input')
    spec = importlib.util.spec_from_file_location('trained_reader', source)
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    cfg, opt, _, test = data()
    seed_all(m['seed'])
    dino = make_base(cfg, opt).foundation.dino.eval().requires_grad_(False)
    ck = load(parent/'last.pth')
    reader.need(digest_state(dino.state_dict()) == end['backbone'] == ck['backbone'] and
                ck['identity']==m['identity'] and ck['step']==1556, 'State mismatch')
    model = nn.ModuleDict({'coarse':reader.Coarse(torch.tensor(m['priors']),torch.ones(16)),
                           'live':reader.Read(), 'plain':reader.Read()}).cuda().eval()
    model.load_state_dict(ck['model'])
    reader.need(digest_state(model.state_dict())==end['weights'],'Weights changed')
    info = dict(script=file_sha256(Path(__file__)),source=m['source'],lock=lock,test=True,
                parent=m['identity'],checkpoint=end['checkpoint'],stage=file_sha256(stage),n=len(test),
                no_training=True,feature_cache=False,weights=end['weights'],batch=m['batch'])
    key = object_sha256(info)
    root.mkdir()
    atomic(root/'manifest.json',dict(identity=key, **info))
    log(root,'start',identity=key)
    with np.load(stage,allow_pickle=False) as archive:
        names=archive['names'].tolist()
    reader.need(len(names)==len(test)==4572 and names==[item.file_name for item in test.samples], 'Row order')
    loader = OrderedImages(test,cfg,m['batch'],4,m['seed'])
    pos, rows = 0, {}
    for batch in loader.order(list(range(len(test)))):
        n = check_batch_names([batch],names,pos)
        raw = reader.encode(dino,batch)
        outputs = reader.audit(model,raw,None,False)
        if not pos:
            again = reader.audit(model,raw,None,False)
            reader.need(all(torch.equal(z,again[k]) for k,z in outputs.items()),'Unstable predictions')
        outputs['y'] = truth(batch).bool()
        for k,v in outputs.items():
            reader.need(torch.isfinite(v).all(), 'Nonfinite')
            rows.setdefault(k,[]).append(v.cpu().numpy())
        pos += n
        if pos%900==0 or pos==len(test):
            log(root,'predict',n=pos)
    reader.need(pos==len(names) and digest_state(model.state_dict())==end['weights'] and
                digest_state(dino.state_dict())==end['backbone'], 'State drift')
    out = {k:np.concatenate(v) for k,v in rows.items()}
    with np.load(stage,allow_pickle=False) as archive:
        reader.need(np.array_equal(out['y'],archive['y']),'Label mismatch')
    sha=atomic_npz(root/'read.npz',names=np.array(names),**out)
    atomic(root/'COMPLETE.json',dict(identity=key,files={'read':sha},n=pos,test=True,weights=end['weights']))
    log(root,'complete',n=pos,sha=sha)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--lock',required=True)
    run(**vars(parser.parse_args()))
