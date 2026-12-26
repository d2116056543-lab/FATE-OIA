"""Read localised traffic conditions, never save encoder features or dense maps."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import ci29_parent as parent
import ci30_predicate as ci30
import ci32_ground as ground
from ci29_parent import check, sha, SEED


def regions(q, adaptive=True):
    # Canonical orientation: look outwards from the predicted ego road edge on each row.
    check(q.ndim==4 and q.shape[1:]==(45,80,8),'Grid order')
    b=len(q)
    x=torch.arange(80,device=q.device).float()-39.5
    y=torch.arange(45,device=q.device).float()
    width=(3.+(y-21.).clamp_min(0.)*1.02)[None,:,None]
    direct=q[...,0]
    anchor=direct*torch.exp(-.5*(x/(1.35*width))**2)
    mass=anchor.sum(-1,keepdim=True)
    mu=(x*anchor).sum(-1,keepdim=True)/mass.clamp_min(1.e-6)
    sigma=(((x-mu)**2*anchor).sum(-1,keepdim=True)/mass.clamp_min(1.e-6)).sqrt()
    reliable=(mass/width).clamp(0.,1.) if adaptive else torch.zeros_like(mass)
    center=reliable*mu.clamp(-10.,10.)
    half=width+reliable*((1.73*sigma).clamp(.55*width,1.55*width)-width)
    sides=[]
    for sign in (-1.,1.):
        d=(x-center)*sign/half
        # Boundary, adjacent surface and ego surface are observed separately.
        masks=torch.stack([torch.exp(-.5*((d-a)/s)**2) for a,s in
                           [(1.,.25),(1.9,.58),(.25,.5)]],-1)
        out=[]
        for lo,hi in [(20,27),(27,35),(35,45)]:
            mask=masks[:,lo:hi].flatten(1,2).transpose(1,2)
            mask=mask/mask.sum(-1,keepdim=True).clamp_min(1.e-6)
            out.append(mask@q[:,lo:hi].flatten(1,2))
        sides.append(torch.stack(out,1))
    result=torch.stack(sides,1)
    check(result.shape==(b,2,3,3,8),'Bad predicate layout')
    return result


def smoke():
    torch.manual_seed(9907)
    x=torch.rand(3,45,80,8)
    for dynamic in (True,False):
        torch.testing.assert_close(regions(x.flip(2),dynamic).flip(1),regions(x,dynamic),atol=1.e-6,rtol=1.e-5)
        torch.testing.assert_close(regions(x[:1],dynamic),regions(x,dynamic)[:1])
    q=torch.zeros_like(x);q[:,:,0:34,2]=1
    check((regions(q)[:,0,:,:,2]>regions(q)[:,1,:,:,2]).all(),'Side order')
    check(regions(q)[...,:2].abs().max()==0,'Empty channel leakage')
    check(torch.isfinite(regions(q)).all(),'Missing road fallback')
    check((regions(x,True)-regions(x,False)).abs().max()>.001,'Inactive geometry')
    net=ground.Ground()
    inp=torch.zeros(1,144,25,1152); inp[0,2*16+8,3*5+2,0]=1.
    net.head=nn.Identity()
    out=net(inp[...,:8])+net.weight.log()
    check(out[0,13,42,0]==1 and out.sum()==1,'Inverted fine grid')
    print('geometry tests passed',flush=True)


@torch.no_grad()
def view(p,models,rgb):
    raw,_,z=parent.encode(p,rgb)
    q=models['real'](raw).sigmoid()
    return z,dict(aligned=regions(q),fixed=regions(q,False),displaced=regions(models['displaced'](raw).sigmoid()))


@torch.no_grad()
def observe(p,models,rgb):
    z,q=view(p,models,rgb)
    r,v=view(p,models,rgb.flip(-1))
    out={k:.75*u+.25*v[k].flip(1) for k,u in q.items()}
    return z.cpu().numpy(),r.cpu().numpy(),{k:v.cpu().numpy() for k,v in out.items()}


def run(root,mode,source):
    from fate_oia.engine.ci26_base import OrderedImages,atomic,log,truth,prefix,digest_state,object_sha256
    from fate_oia.engine.ci27_replay import atomic_npz
    from fate_oia.engine.train_ci26 import check_batch_names,verify_space
    smoke()
    end=parent.read(source/'COMPLETE.json')
    ck=source/'ground.pth'
    check(sha(ck)==end['model'] and sha(source/'membership.json')==end['membership'],'Grounding weights')
    state=torch.load(ck,map_location='cpu',weights_only=True)
    cfg=state['meta']
    check(cfg['identity']==end['identity'] and cfg['mode']==mode and cfg['script']==sha(Path(ground.__file__))
          and state['epoch']==cfg['epochs'],'Grounding protocol')
    p=parent.prepare(mode)
    root.mkdir(exist_ok=False)
    models=nn.ModuleDict({k:ground.Ground() for k in ['real','displaced']})
    models.load_state_dict(state['state']);models.requires_grad_(False).cuda().eval()
    check(p.ck==cfg['parent'] and cfg['public']==p.public,'Parent does not match')
    field=p.net['field']
    edges=(field.signs*torch.nn.functional.softplus(field.factor)).tolist()
    prior=field.prior.tolist()
    meta=dict(mode=mode,script=sha(Path(__file__)),layer=sha(Path(ci30.__file__)),ground=end['model'],
              parent=p.ck,public=p.public,single_model=True,tau=p.tau.tolist(),prior=prior,edges=edges,
              fields=ground.FIELDS,view=[.75,.25],visual_cache=False,fit=len(p.fit),eval=len(p.outer),
              params=sum(v.numel() for v in models['real'].parameters()),head=digest_state(p.net.state_dict()))
    meta['identity']=object_sha256(meta)
    atomic(root/'manifest.json',meta)
    log(root,'read_start',n=len(p.fit),free=verify_space(root,p.opt))
    files={}; loader=OrderedImages(p.ds,p.cfg,30,4,SEED)
    splits=[('fit',p.fit),('cal',p.cal),('outer',p.outer)]
    for tag,ids in splits:
        if not len(ids): continue
        ds=p.eval_ds if tag=='outer' else p.ds
        if ds is not p.ds: loader=OrderedImages(ds,p.cfg,30,3,SEED+1)
        names=[ds.samples[i].file_name for i in ids]
        rows={}; pos=0
        if tag=='outer':
            ref=Path('../ci29_single_pilot01/outer.npz') if mode=='pilot' else Path('../ci29_single_full01/development.npz')
            with np.load(ref,allow_pickle=False) as a:
                check(a['names'].tolist()==names and np.array_equal(a['y'],p.y),'Outer identity')
                orig,flip=a['z'],a['flip']
        for batch in loader.order(ids):
            size=check_batch_names([batch],names,pos); sl=slice(pos,pos+size)
            rgb=batch['image'].cuda(non_blocking=True)
            z,f,q=observe(p,models,rgb)
            y=truth(batch).numpy().astype(bool)
            if tag=='outer':
                check(np.array_equal(p.y[sl],y) and np.array_equal(orig[sl],z) and np.array_equal(flip[sl],f),
                      'Parent RGB replay mismatch')
            logits=ci30.signed_readout(z,f,edges,prior)
            for k,a in dict(base=logits,y=y,**q).items(): rows.setdefault(k,[]).append(a)
            pos+=size
            if pos%1500==0 or pos==len(ids) or pos==size:
                log(root,'read',split=tag,n=pos,total=len(ids),peak_mib=torch.cuda.max_memory_reserved()//2**20)
        packed={k:np.concatenate(v) for k,v in rows.items()}
        check(pos==len(ids) and all(np.isfinite(a).all() for a in packed.values()),'Incomplete reads')
        # These are named per-region probabilities, not DINO features or cached inputs.
        files[tag+'.npz']=atomic_npz(root/(tag+'.npz'),names=np.array(names),
                                    group=np.array([prefix(n) for n in names]),**packed)
    check(digest_state(p.net.state_dict())==meta['head'] and digest_state(p.backbone.state_dict())==p.public,
          'Frozen weights changed')
    atomic(root/'COMPLETE.json',dict(identity=meta['identity'],files=files,exact=True,n=len(p.outer)))
    log(root,'complete',n=len(p.outer),files=files)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--mode',choices=['pilot','full'],required=True)
    ap.add_argument('--source',type=Path,required=True)
    run(**vars(ap.parse_args()))
