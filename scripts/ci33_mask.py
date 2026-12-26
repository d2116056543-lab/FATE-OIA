"""Frozen pilot RGB perturbations. Keep per-label effects, never feature tensors."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import ci29_parent as parent
import ci30_predicate as layer
import ci32_ground as ground
from ci29_parent import check, sha, read

NAMES=('geometry','predicate','shift40','context')
AREA=216
CHUNK=300
PRIOR='761ea6b00b0ab5331c7b1952237462d29a641033e1de56014ebdc24596ac963d'
VERIFIED={'cal0.npz':'a9597bfc4aafbc9724cbb06444f6e974dc32d730b35492264b3813f74ad99e4d',
          'cal300.npz':'b59dc21f8f76a61658e93b13e43b82541c57c1675122491cae3cc6d0d7da214c'}


def masks(q, side):
    y=torch.arange(45,device=q.device)[None,:,None].float()
    x=(torch.arange(80,device=q.device)[None,None,:]-39.5)*side
    w=4.+.95*(y-21).clamp_min(0)
    zone=(x>=2)&(y>=18)&(y<44)
    geo=(-.5*((x/w-1.35)/.6)**2-.5*((y-31.)/10.)**2).exp()
    ctx=(x<0)&(y>=7)&(y<35)
    bg=(-.5*((x+20)/12.)**2-.5*((y-20.)/8.)**2).exp()
    def evidence(p):
        # The first two channels locate surface transitions, not unoccupied space.
        road=F.avg_pool2d(p[...,0:2].permute(0,3,1,2),7,1,3)
        edge=(road[:,0]*road[:,1]).sqrt()
        block=torch.maximum(p[...,3],torch.maximum(p[...,2],p[...,7]))
        return (.10+geo)*(.03+edge+block)
    def take(score,region):
        score=score.expand(len(q),-1,-1).masked_fill(~region,-1.).flatten(1)
        idx=score.topk(AREA,1).indices
        check((score.gather(1,idx)>=0).all().item(),'Outside intended zone')
        return torch.zeros_like(score).scatter_(1,idx,1.).view(len(q),1,45,80)
    return [take(geo,zone),take(evidence(q),zone),take(evidence(q.roll(40,2)),zone),take(bg,ctx)]


def perturb(rgb,blur,mask):
    alpha=F.interpolate(mask,size=rgb.shape[2:],mode='bilinear',align_corners=False)
    return rgb+alpha*(blur-rgb)


@torch.no_grad()
def experiment(root,source,previous):
    from fate_oia.engine.ci26_base import OrderedImages,atomic,log,truth,digest_state,object_sha256
    from fate_oia.engine.ci27_replay import atomic_npz
    from fate_oia.engine.train_ci26 import verify_space,check_batch_names
    p=parent.prepare('pilot')
    end=read(source/'COMPLETE.json'); ck=source/'ground.pth'
    check(sha(ck)==end['model'] and sha(source/'membership.json')==end['membership'],'Spatial weights')
    state=torch.load(ck,map_location='cpu',weights_only=True); cfg=state['meta']
    check(cfg['identity']==end['identity'] and cfg['mode']=='pilot' and cfg['script']==sha(Path(ground.__file__))
          and state['epoch']==cfg['epochs'] and cfg['parent']==p.ck and cfg['public']==p.public,'Source mismatch')
    maps=torch.nn.ModuleDict({k:ground.Ground() for k in ('real','displaced')})
    maps.load_state_dict(state['state']);maps.requires_grad_(False).cuda().eval()
    field=p.net['field']; edges=(field.signs*F.softplus(field.factor)).tolist(); prior=field.prior.tolist()
    ref=Path('../ci29_single_pilot01'); hashes=read(ref/'COMPLETE.json')['files']
    meta=dict(script=sha(Path(__file__)),ground=end['model'],parent=p.ck,model=digest_state(p.net.state_dict()),
              maps=digest_state(maps.state_dict()),public=p.public,files=hashes,arms=NAMES,area=AREA,
              view=[.75,.25],margin=1.25,tau=p.tau.tolist(),feature_cache=False,uses_test=False,
              input_code={f.name:sha(f) for f in sorted(Path(__file__).parent.glob('*.py'))})
    if previous:
        old=read(previous/'manifest.json')
        check(old['identity']==PRIOR==object_sha256({k:v for k,v in old.items() if k!='identity'}),'Previous run')
        check(all(old[k]==json.loads(json.dumps(v)) for k,v in meta.items() if k not in ('input_code','script')),'Previous protocol')
        meta['imported']=VERIFIED
    meta['identity']=object_sha256(meta)
    root.mkdir(exist_ok=True)
    check(not (root/'COMPLETE.json').exists(),'Finished run')
    if (root/'manifest.json').exists():
        check(read(root/'manifest.json')==json.loads(json.dumps(meta)),'Mismatched resume')
    else: atomic(root/'manifest.json',meta)
    log(root,'loaded',free=verify_space(root,p.opt),identity=meta['identity'])
    loader=OrderedImages(p.ds,p.cfg,30,3,parent.SEED)
    files={}; coverage={}
    for split,allowed in [('cal',p.cal),('outer',p.outer)]:
        path=ref/(split+'.npz');check(sha(path)==hashes[path.name],'Parent predictions')
        with np.load(path,allow_pickle=False) as f:
            names=f['names'].tolist();z=f['z'];flip=f['flip'];y=f['y']
            base=layer.signed_readout(z,flip,edges,prior)
        ids={p.ds.samples[i].file_name:i for i in allowed}
        check(len(ids)==len(names) and set(names)==set(ids),'Split membership')
        # No truth in filter. Non-boundary rows stay exactly unchanged by policy.
        valid=(abs(base[:,2:4]-layer.logit(p.tau[2:4]))<=1.25).any(1)
        select=np.flatnonzero(valid);coverage[split]=len(select);chunks=[]
        order=[ids[k] for k in names]; selected=[names[i] for i in select]
        log(root,'scope',split=split,n=len(names),selected=len(select))
        for start in range(0,len(select),CHUNK):
            stop=min(start+CHUNK,len(select));fname=split+str(start)+'.npz';out=root/fname
            if previous and fname in VERIFIED:
                old=previous/fname
                check(read(previous/(fname+'.json'))==dict(sha=VERIFIED[fname],identity=PRIOR) and
                      sha(old)==VERIFIED[fname],'Imported block changed')
                with np.load(old,allow_pickle=False) as saved:
                    check(np.array_equal(saved['idx'],select[start:stop]) and np.isfinite(saved['z']).all(),'Old block order')
                    chunks.append((saved['z'],saved['iou_fraction']))
                log(root,'imported',split=split,n=stop,file=fname)
                continue
            if not (root/(fname+'.json')).exists():
                values=[];overlap=[];pos=start
                lo=(int(select[start])//30)*30;hi=(int(select[stop-1])//30+1)*30
                for batch in loader.order(order[lo:hi]):
                    width=check_batch_names([batch],names,lo);idx=np.arange(lo,lo+width);lo+=width
                    mask=valid[idx]&(idx>=select[start])&(idx<=select[stop-1])
                    if not mask.any(): continue
                    check(np.array_equal(y[idx],truth(batch).cpu().numpy()),'Wrong row')
                    rgb=batch['image'].cuda(non_blocking=True)
                    raw,_,native=parent.encode(p,rgb);q=maps['real'](raw).sigmoid();del raw
                    other,_,mirror=parent.encode(p,rgb.flip(-1));q=.75*q+.25*maps['real'](other).sigmoid().flip(2);del other
                    check(np.array_equal(z[idx],native.cpu().numpy()) and np.array_equal(flip[idx],mirror.cpu().numpy()),
                          'Base replay original order at '+str(idx[0]))
                    n=int(mask.sum());check(np.array_equal(idx[mask],select[pos:pos+n]),'Selection order')
                    keep=torch.as_tensor(mask,device=rgb.device);rgb=rgb[keep];q=q[keep]
                    blur=F.interpolate(F.avg_pool2d(rgb,24,24,ceil_mode=True),size=rgb.shape[-2:],mode='bilinear',align_corners=False)
                    out_batch=[]; same=[]
                    for sign in (-1,1):
                        mm=masks(q,sign);arr=[]
                        check(all((a.sum((1,2,3))==AREA).all().item() for a in mm),'Unequal area')
                        same.append(torch.stack([(mm[1]*v).sum((1,2,3))/AREA for v in mm],1).cpu().numpy())
                        for mask in mm:
                            altered=perturb(rgb,blur,mask)
                            a=parent.encode(p,altered)[2].cpu().numpy(); b=parent.encode(p,altered.flip(-1))[2].cpu().numpy()
                            arr.append(layer.signed_readout(a,b,edges,prior))
                        out_batch.append(np.stack(arr,1))
                    values.append(np.stack(out_batch,1));overlap.append(np.stack(same,1));pos+=n
                    if pos==n or pos%90==0 or pos==stop:
                        log(root,'measured',split=split,n=pos,total=len(select),peak=torch.cuda.max_memory_reserved()//2**20)
                check(pos==stop,'Incomplete chunk')
                digest=atomic_npz(out,idx=select[start:stop],z=np.concatenate(values),iou_fraction=np.concatenate(overlap))
                atomic(root/(fname+'.json'),dict(sha=digest,identity=meta['identity']))
            receipt=read(root/(fname+'.json'))
            check(receipt['sha']==sha(out) and receipt['identity']==meta['identity'],'Foreign chunk')
            with np.load(out,allow_pickle=False) as chunk:
                check(np.array_equal(chunk['idx'],select[start:stop]) and np.isfinite(chunk['z']).all(),'Chunk membership')
                chunks.append((chunk['z'],chunk['iou_fraction']))
        effect,overlap=[np.concatenate(part) for part in zip(*chunks)]
        check(effect.shape==(len(select),2,4,25) and (overlap[:,:,1]==1.).all(),'Incomplete effects')
        files[split+'.npz']=atomic_npz(root/(split+'.npz'),idx=select,base=base[select],z=effect,
            overlap=overlap,names=np.array(selected),identity=meta['identity'])
        log(root,'split_complete',split=split,n=len(select),digest=files[split+'.npz'])
    check(all(digest_state(module.state_dict())==meta[key] for module,key in
              [(p.net,'model'),(p.backbone,'public'),(maps,'maps')]),'Weight drift')
    atomic(root/'COMPLETE.json',dict(identity=meta['identity'],files=files,exact=True,coverage=coverage))
    log(root,'complete',coverage=coverage)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--source',type=Path,default=Path('../ci29_ci32ground01'))
    ap.add_argument('--previous',type=Path)
    experiment(**vars(ap.parse_args()))
