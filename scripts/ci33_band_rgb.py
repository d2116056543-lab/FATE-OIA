"""Fixed-grid RGB bandwidth intervention on the frozen, training-side CI33 pilot."""
import argparse
from pathlib import Path

import numpy as np
import torch

from ci33_arbitrate_rgb import setup, probe, model, image, WEIGHT, PARENT, digest_state, log, atomic
from ci33_ground_verify import load, digest, read, audit, dec, check, count, axis
from fate_oia.engine.ci27_replay import atomic_npz
from fate_oia.transforms import AspectRatioLetterboxTransform


PLAN = dict(primary='native', control='360x640', input=[720,1280], grid=[45,80], layers=[3,7,12],
            batch=5, views=2, mirror=.25, fit=False, cache=False, uses_development=False,
            cal=1312, outer=3124, reason_budget=48, action_budget=96,
            gate='outer both macro gains, nonnegative equal-volume TP both tasks; cal positive action AP')


def original(im):
    check(im.size == (1280,720), 'Unexpected original dimensions')
    return AspectRatioLetterboxTransform(720,1280)(im)


@torch.no_grad()
def encode(p, rgb):
    check(tuple(rgb.shape[1:]) in ((3,720,1280),(3,360,640)) and not p.backbone.training, 'Wrong RGB')
    levels = []
    with torch.autocast('cuda',dtype=torch.bfloat16):
        x = p.backbone.prepare(rgb)
        check(x.shape[1:] == (3605,384), 'Token count')
        for i, block in enumerate(p.backbone.blocks,1):
            x = block(x)
            if i in PLAN['layers']:
                levels.append(p.backbone.norm(x)[:,5:])
    return p.mod.source.reducer(torch.stack(levels,1)).float()


@torch.no_grad()
def observe(p, rgb):
    raw = torch.cat([encode(p,v) for v in (rgb,rgb.flip(-1))])
    field, local, aux, _, _ = model.predict(p.mod,p.net,raw,'live')
    static = model.predict(p.mod,p.net,raw,'static')
    check(torch.equal(static[1]['z'][:,4:],local['z'][:,4:]), 'Static control drift')
    for key, k in [('ar',48),('aa',96)]:
        check((aux[key].ne(0).sum(-1)==k).all(), 'Budget')
    shift = 1. - (aux['aa'].gt(0)&static[2]['aa'].gt(0)).sum(-1)/96.
    outputs = dict(views=local['z'], field=field['z'], static=static[1]['z'], shift=shift)
    return {k:torch.stack(t.chunk(2),1).cpu().numpy() for k,t in outputs.items()}


def run(data, root, smoke):
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision('high')
    ds, _, cal, outer, targets, groups = probe.prepare(data)
    p=setup(data,data/'ci33_mid01');p.net.requires_grad_(True)
    spec=read(data/PARENT/'joint_replay.json')['spec']
    ref=data/'ci33_ground01'
    old={part:load(data,ref,part) for part in ('outer','cal')}
    check(not set(groups[cal])&set(groups[outer]),'Source overlap')
    files=['ci33_band_rgb.py','ci33_arbitrate_rgb.py','ci28_trunk.py','ci33_witness.py','ci33_query_probe.py']
    m=dict(plan=PLAN, spec=spec, weight=WEIGHT, parent=audit.sha(ref/'COMPLETE.json'),
           backbone=digest_state(p.backbone.state_dict()), split=read(data/'ci33_local_rgb.json')['split'],
           code={k:audit.sha(Path(__file__).with_name(k)) for k in files})
    m['identity']=digest(m)
    low,_=next(probe.batches(ds,outer,5,0));rgb=low['image'].cuda()
    with torch.no_grad():
        torch.testing.assert_close(encode(p,rgb),image.encode(p,rgb)[:len(rgb)],rtol=0,atol=0)
    with np.load(ref/'outer.npz',allow_pickle=False) as archive:
        np.testing.assert_array_equal(observe(p,rgb)['views'],archive['views'][:5])
    ds.transform=original
    if not smoke:
        root.mkdir(exist_ok=False);atomic(root/'manifest.json',m);log(root,'init',identity=m['identity'],matched_low=True)
    results={}
    for part, ids in [('cal',cal),('outer',outer)]:
        names=[ds.samples[i].file_name for i in ids];y=targets[ids].astype(bool)
        np.testing.assert_array_equal(old[part]['names'],names);np.testing.assert_array_equal(old[part]['y'],y)
        rows={};n=0
        for batch,ix in probe.batches(ds,ids,PLAN['batch'],0):
            out=observe(p,batch['image'].cuda());n+=len(ix)
            if smoke:
                print('PASS: exact low logit replay; native',out['views'].shape,flush=True);return
            for k,v in out.items():rows.setdefault(k,[]).append(v)
            if n in (5,len(ids)) or n%250==0:
                log(root,part,n=n,peak_mb=torch.cuda.max_memory_reserved()//2**20)
        values={k:np.concatenate(v) for k,v in rows.items()};v=values['views']
        check(n==len(ids) and np.isfinite(v).all() and digest_state(p.net.state_dict())==WEIGHT and
              digest_state(p.backbone.state_dict())==m['backbone'] and not any(t.grad is not None for t in p.net.parameters()),'Drift')
        z=axis.read(v[:,0],v[:,1],spec);cut=dec.logit(spec['tau'])
        h=atomic_npz(root/(part+'.npz'),names=np.asarray(names),y=y,**values)
        results[part]=dict(n=n,sha=h,base=count(y,old[part]['live']>=cut),native=count(y,z>=cut))
        print(part,results[part],flush=True)
    atomic(root/'COMPLETE.json',dict(identity=m['identity'],results=results));log(root,'complete',identity=m['identity'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',required=True,type=Path);parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--smoke',action='store_true')
    run(**vars(parser.parse_args()))
