"""Frozen training-side counterfactual: transport the query lift, not image representations."""
import argparse
from pathlib import Path
import math

import numpy as np
import torch
from torch.nn import functional as F

from ci33_arbitrate_rgb import setup, probe, model, image, WEIGHT, PARENT, digest_state, log, atomic
from ci33_ground_verify import load, digest, read, audit, check, dec, count, axis
from fate_oia.engine.ci27_replay import atomic_npz
from fate_oia.utils.aie_hashes import file_sha256


PLAN=dict(cal=1312,outer=3124,batch=5,fit=False,cache=False,development=False,top=96,mirror=.25,
          primary='lift',controls=['live','static','shift','whole','wrong'],mix=.5,
          criteria='both positive macro deltas, positive ordered contribution, equal TP >=10/1, '
                   'action delta lower 95%>0, beat shift and wrong >=5 matched action TP and p<.025 each')


def reflect(x,mode='lift'):
    # The image contains 9x16 cells with 5x5 patches per cell, not a rasterized 45x80 array.
    u=x.roll(len(x)//2,0)[:,[0,1,3,2]].unflatten(-1,(9,16,5,5)).flip((-3,-1))
    if mode=='shift':u=u.roll(8,-3)
    if mode=='wrong':u=u[:,[1,0,3,2]]
    return u.flatten(-4)


def requery(q,v,c,d,field,f,mod):
    peak,ix=q.topk(96,-1); a=torch.zeros_like(q).scatter_(2,ix,peak.softmax(-1)); h=a@v
    u=d.path[0](h)+d.path[1](c)+d.path[2](h*d.path[3](c).tanh())
    da=(F.gelu(F.layer_norm(u,(128,)))*d.aout).sum(-1)
    en=field['energy']+da@f.states.T
    return mod.addon.marginal(en,f.states),a


@torch.no_grad()
def collect(p,rgb):
    raw=image.encode(p,rgb);field,local,aux,_,_=model.predict(p.mod,p.net,raw,'live')
    f=p.net['field']; d=p.net['detail']; c=aux['c']; k,v=d.kv(raw.flatten(1,2)).chunk(2,-1)
    k=F.layer_norm(k+d.pos(f.geo),(128,)); v=F.layer_norm(v,(128,)); v=v-v.mean(1,keepdim=True)
    def scores(u):return F.layer_norm(d.aq+d.cond(u),(128,))@k.transpose(1,2)/math.sqrt(128)
    live=scores(c); static=scores(torch.zeros_like(c)); lift=live-static
    q={'live':live,'static':static,'whole':.5*(live+reflect(live))}
    for mode in ['lift','shift','wrong']:
        q[mode]=static+.5*(lift+reflect(lift,mode))
    torch.testing.assert_close(reflect(reflect(lift)),lift,rtol=0,atol=0)
    outputs={}; a0=aux['aa']; weights={}
    for tag,t in q.items():
        a,w=requery(t,v,c,d,field,f,p.mod); weights[tag]=w
        if tag=='live':
            check(torch.equal(a,local['z'][:,:4]) and torch.equal(w,a0),'Live replay')
        check((w.gt(0).sum(-1)==96).all(),'Address budget')
        outputs[tag]=a
        outputs[tag+'_changed']=(a0.gt(0)&w.eq(0)).sum(-1).byte()
    # No image features are archived. The diagnostic tensors are scalar address statistics.
    def aff(a,b):return (a*b).sqrt().sum(-1)
    def cos(a,b):return F.cosine_similarity(a,b,dim=-1)
    a1=weights['static']; admitted=a0.gt(0)&a1.eq(0); displaced=a1.gt(0)&a0.eq(0)
    def stability(mask):
        return (mask&reflect(mask)).sum(-1)/mask.sum(-1).clamp_min(1)
    outputs['stats']=torch.stack([aff(a0,reflect(a0)),aff(a1,reflect(a1)),aff(a0,a1),
                                  stability(admitted),stability(displaced),cos(lift,reflect(lift)),
                                  cos(lift,reflect(lift,'shift')),lift.std(-1),a0.square().sum(-1),
                                  a1.square().sum(-1),cos(aux['h'],c),c.norm(dim=-1)],-1)
    return {k:torch.stack(t.chunk(2),1).cpu().numpy() for k,t in outputs.items()}


def run(data,root,smoke):
    torch.set_num_threads(3);torch.set_float32_matmul_precision('high')
    ds,_,cal,outer,y,groups=probe.prepare(data);ref=data/'ci33_ground01'
    check(not set(groups[cal])&set(groups[outer]),'Source leak')
    p=setup(data,data/'ci33_mid01');p.net.requires_grad_(True);backbone=digest_state(p.backbone.state_dict())
    spec=read(ref/'manifest.json')['spec']; hashes=read(data/'ci27_scan01/data.json')['hashes']
    m=dict(plan=PLAN,parent=audit.sha(ref/'COMPLETE.json'),weight=WEIGHT,backbone=backbone,spec=spec,
           code={k:audit.sha(Path(__file__).with_name(k)) for k in ['ci33_lift_rgb.py','ci33_witness.py',
                 'ci33_arbitrate_rgb.py','ci33_query_probe.py','ci33_image.py']})
    m['identity']=digest(m); results={}
    if not smoke:
        root.mkdir(exist_ok=False);atomic(root/'manifest.json',m);log(root,'init',identity=m['identity'])
    for part,ids in [('cal',cal),('outer',outer)]:
        old=load(data,ref,part);names=[ds.samples[i].file_name for i in ids];rows={};pos=0
        np.testing.assert_array_equal(names,old['names']);np.testing.assert_array_equal(y[ids],old['y'])
        with np.load(ref/(part+'.npz'),allow_pickle=False) as f:
            np.testing.assert_array_equal(f['names'],names);views=f['views']
        for batch,ix in probe.batches(ds,ids,5,0):
            check(all(file_sha256(ds.samples[i].image_path)==hashes[i] for i in ix),'RGB hash mismatch')
            obs=collect(p,batch['image'].cuda());sl=slice(pos,pos+len(ix));pos+=len(ix)
            np.testing.assert_array_equal(obs['live'],views[sl,:,:4])
            if pos==5:
                with torch.no_grad():
                    flip=model.predict(p.mod,p.net,image.encode(p,batch['image'].cuda()),'static')[1]['z']
                    np.testing.assert_array_equal(obs['static'],torch.stack(flip[:,:4].chunk(2),1).cpu().numpy())
            if smoke:
                print('LIFT_OK',part,pos,obs['stats'].shape,{k:float(v.mean()) for k,v in obs.items() if k.endswith('changed')});return
            for k,v in obs.items():rows.setdefault(k,[]).append(v)
            if pos==5 or pos%400==0 or pos==len(ids):log(root,part,n=pos,peak=torch.cuda.max_memory_reserved()//2**20)
        check(pos==len(ids)==PLAN[part] and digest_state(p.net.state_dict())==WEIGHT and
              digest_state(p.backbone.state_dict())==backbone and all(t.grad is None for t in p.net.parameters()),'Drift')
        h=atomic_npz(root/(part+'.npz'),names=np.asarray(names),**{k:np.concatenate(v) for k,v in rows.items()})
        results[part]=dict(n=pos,sha=h,exact=True);print(part,results[part],flush=True)
    atomic(root/'COMPLETE.json',dict(identity=m['identity'],results=results));log(root,'complete',identity=m['identity'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--smoke',action='store_true');run(**vars(p.parse_args()))
