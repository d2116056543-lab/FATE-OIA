"""One extra, weight-tied predicate read on the training-side pilot, no score averaging."""
import argparse
from pathlib import Path
import numpy as np
import torch

from ci33_sbef_rgb import (setup, probe, model, image, WEIGHT, digest_state, log, atomic, digest,
                           read, audit, check, dec, archive, atomic_npz, file_sha256)


PLAN=dict(arms=['live','peer','wrong','self','all','single','reverse'],primary='peer',batch=5,
          n=3124,mirror=.25,cache=False,development=False,fit=False,steps=1,
          source='raw local residual, sign intersection of aligned views, smaller absolute value',
          target='other 20 inputs of each predicate query only; discard first prediction',
          gate='both macros up; quota +5/+2; >=3 action quota advantage and one-sided prefix p<.05 '
               'against wrong, self and single; conditional support/restriction AP nondecreasing')


def consensus(d):
    check(len(d)%2==0 and d.shape[1]==21,'Expected aligned batch')
    other=d.roll(len(d)//2,0)[:,dec.SIDE.tolist()]
    return torch.where(d*other>0,d.sign()*torch.minimum(d.abs(),other.abs()),0.)


def revise(d,z,mode):
    x=consensus(d)
    if mode=='wrong':
        x=x.unflatten(1,(7,3)).roll(1,2).flatten(1,2)
    if mode=='reverse': x=-x
    if mode=='single': x=d
    check(mode in PLAN['arms'][1:],'Unknown arm')
    return (z+x).tanh()-z.tanh()


def revise_query(module,delta,mode):
    def hook(layer,inputs,out):
        # The diagonal is masked in the query input, not in the subsequent visual response.
        w=layer.weight[:,4:].reshape(21,-1,21)
        mask=torch.eye(21,device=delta.device,dtype=torch.bool)
        if mode=='self': w=w*mask[:,None,:]
        elif mode!='all': w=w*(~mask[:,None,:])
        return out+(w[None]*delta[:,None,None,:]).sum(-1).flatten(1)
    return module.register_forward_hook(hook)


@torch.no_grad()
def observe(p,im,smoke):
    raw=image.encode(p,im)
    f,loc,ctx,_,_=model.predict(p.mod,p.net,raw,'live')
    z=f['z'][:,4:]
    d=loc['z'][:,4:]-z
    rows=dict(live=loc['z'],residual=d,consensus=consensus(d))
    for k in (['zero'] if smoke else [])+PLAN['arms'][1:]:
        delta=torch.zeros_like(d) if k=='zero' else revise(d,z,k)
        h=revise_query(p.net['detail'].rq,delta,k)
        try:
            g,out,a,_,_=model.predict(p.mod,p.net,raw,'live')
        finally:
            h.remove()
        check(torch.equal(g['z'],f['z']),'Changed first pass')
        if k=='zero':
            check(torch.equal(out['z'],loc['z']),'Zero update changed the result')
            continue
        rows[k]=out['z']
        for key,budget in [('ar',48),('aa',96)]:
            check((a[key].gt(0).sum(-1)==budget).all(),'Changed budget')
            rows[k+'_'+key]=(a[key].eq(0)&ctx[key].gt(0)).sum(-1).byte()
    return {k:torch.stack(v.chunk(2),1).cpu().numpy() for k,v in rows.items()}


def run(data,root,smoke=False):
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision('high')
    ds,_,cal,ids,y,g=probe.prepare(data)
    check(not set(g[cal])&set(g[ids]),'Source overlap')
    old=archive(data,data/'ci33_lift01','outer')
    np.testing.assert_array_equal([ds.samples[i].file_name for i in ids],old['names'])
    np.testing.assert_array_equal(y[ids],old['y'])
    p=setup(data,data/'ci33_mid01')
    # Match the pilot replay's tensor layout. observe() still runs under no_grad.
    p.net.requires_grad_(True)
    meta=dict(plan=PLAN,parent=old['source'],weight=WEIGHT,backbone=digest_state(p.backbone.state_dict()),
              code={k:audit.sha(Path(__file__).with_name(k)) for k in ['ci33_recheck_rgb.py','ci33_witness.py',
                    'ci33_sbef_rgb.py','ci33_arbitrate_rgb.py','ci33_query_probe.py','ci33_image.py','ci33_lift_verify.py']})
    meta['identity']=digest(meta)
    hashes=read(data/'ci27_scan01/data.json')['hashes']
    if not smoke:
        root.mkdir(exist_ok=False)
        atomic(root/'manifest.json',meta)
        log(root,'init',identity=meta['identity'])
    rows={}
    pos=0
    for batch,ix in probe.batches(ds,ids,5,0):
        check(all(file_sha256(ds.samples[i].image_path)==hashes[i] for i in ix),'RGB mismatch')
        obs=observe(p,batch['image'].cuda(),smoke)
        reference=old['views']['live'][pos:pos+len(ix)]
        if not np.array_equal(obs['live'],reference):
            print('Drift by column',np.max(abs(obs['live']-reference),axis=(0,1)))
        np.testing.assert_array_equal(obs['live'],reference)
        pos+=len(ix)
        if smoke:
            print('OK',meta['identity'],pos,float(obs['peer_ar'].mean()),float(obs['peer_aa'].mean()))
            return
        for k,v in obs.items(): rows.setdefault(k,[]).append(v)
        if pos==5 or pos%400==0 or pos==len(ids):log(root,'rgb',n=pos)
    check(pos==3124 and digest_state(p.net.state_dict())==WEIGHT and
          digest_state(p.backbone.state_dict())==meta['backbone'],'Model or coverage drift')
    sha=atomic_npz(root/'outputs.npz',names=old['names'],**{k:np.concatenate(v) for k,v in rows.items()})
    atomic(root/'COMPLETE.json',dict(identity=meta['identity'],sha=sha,n=pos))
    log(root,'complete',identity=meta['identity'])


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',type=Path,required=True)
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--smoke',action='store_true')
    run(**vars(ap.parse_args()))
