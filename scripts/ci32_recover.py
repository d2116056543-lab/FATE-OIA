"""Finish evaluation after a lost SSH console. Never run an optimizer or replace a result."""
import argparse
import json
from pathlib import Path
import sys


def recover(root, source, snapshot):
    sys.path.insert(0, str(snapshot.resolve()))
    import torch
    import ci32_trial as job
    from ci29_parent import check, read, sha
    from fate_oia.engine.ci26_base import atomic, console, digest_state, log
    from fate_oia.engine.train_ci26 import shuffled, object_sha256

    check(not any((root / f).exists() for f in ('COMPLETE.json','pred.npz','edits.npz')), 'Output exists')
    original = read(root/'manifest.json')
    check(original['source'] == {p.name:sha(p) for p in snapshot.glob('*.py')}, 'Source changed')
    method={}
    if original.get('reader')=='ci32_interface':
        import ci32_interface
        method['route']=ci32_interface
    if original.get('reader')=='ci32_roles':
        import ci32_roles
        method['route']=ci32_roles
    p, spatial, nets, meta = job.setup(original['mode'], source,**method)
    check(original == meta, 'Inputs or code differ')
    events = [json.loads(t) for t in (root/'events.jsonl').read_bytes().splitlines()]
    orders = [(t['epoch'],t['n'],t['order']) for t in events if t['event']=='coverage']
    check(orders == [(e,len(p.fit),object_sha256(shuffled(p.fit,meta['seed']+e)))
                     for e in range(1,meta['epochs']+1)], 'Training incomplete')
    state = torch.load(root/'reader.pth', map_location='cpu', weights_only=True)
    steps = meta['epochs']*((len(p.fit)+meta['batch']-1)//meta['batch'])
    check(state['identity']==meta['identity'] and state['step']==steps, 'Wrong checkpoint')
    nets.load_state_dict(state['arms'],strict=True)
    check(digest_state(nets.state_dict()) == digest_state(state['arms']), 'Reload failed')
    # The original evaluation used a raw print() for its table; tolerate lost output on replay.
    job.print = lambda *args,**kwargs: console(*args)
    log(root,'evaluation_replay',reader=sha(root/'reader.pth'),program=sha(Path(__file__)))
    table,digest,proof = job.evaluate(root,p,spatial,nets,meta,**method)
    check(all(digest_state(v.state_dict())==meta[k] for v,k in
              [(p.net,'frozen'),(spatial,'maps'),(p.backbone,'public')]),'Frozen drift')
    atomic(root/'COMPLETE.json',dict(identity=meta['identity'],exact=True,steps=steps,n=len(p.outer),
           replay=sha(Path(__file__)),scores=table,files={'pred.npz':digest,'edits.npz':proof,
           'reader.pth':sha(root/'reader.pth'),'gradients.json':sha(root/'gradients.json')}))
    log(root,'complete',n=len(p.outer),primary=table['real']['f1'],proof=proof)


if __name__ == '__main__':
    ap=argparse.ArgumentParser()
    for name in ('root','source','snapshot'):
        ap.add_argument('--'+name,type=Path,required=name!='source')
    recover(**vars(ap.parse_args()))
