"""Fit a frozen channel reflection map from training images, audit on separate source groups."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import ci29_parent as parent
from ci29_parent import SEED,check,sha


def mirror(raw):
    # Both the cell column and the within-cell patch column change under reflection.
    return raw.view(len(raw),9,16,5,5,3,384).flip((2,4)).reshape_as(raw)


def layers(raw):
    return raw.view(-1,3,384).transpose(0,1).contiguous()


def apply(raw,matrix):
    return (layers(raw)@matrix).transpose(0,1).reshape_as(raw)


def solve(xx,xy,count):
    xx,xy=xx.double()/count,xy.double()/count
    penalty=xx.diagonal(dim1=1,dim2=2).mean(1)[:,None,None]*.01
    ridge=penalty*torch.eye(xx.shape[-1],device=xx.device,dtype=xx.dtype)
    lhs=(xx+ridge).cpu().numpy(); rhs=(xy+ridge).cpu().numpy()
    matrix=np.linalg.solve(lhs,rhs)
    check(np.allclose(lhs@matrix,rhs,rtol=1.e-8,atol=1.e-9),'Reflection normal equations')
    return torch.from_numpy(matrix).to(device=xx.device,dtype=torch.float32)


def cosine(x,y):
    b=len(x)
    return F.cosine_similarity(x.reshape(b,-1,3,384),y.reshape(b,-1,3,384),dim=-1).mean(1)


def compare(x,y,t):
    def center(a):
        return a-a.mean((1,2),keepdim=True)
    def fine(a):
        return a-a.mean(2,keepdim=True)
    corrected=apply(x,t)
    return torch.stack([torch.stack([cosine(fn(v),fn(y)) for v in [x,corrected]],1)
                        for fn in (lambda a:a,center,fine)],1)


@torch.no_grad()
def run(root):
    from fate_oia.engine.ci26_base import OrderedImages,atomic,log,object_sha256,digest_state
    from fate_oia.engine.train_ci26 import shuffled,check_batch_names
    from fate_oia.engine.ci27_replay import atomic_npz
    p=parent.prepare('pilot'); fit=shuffled(p.fit,SEED+70)[:512]; val=p.cal
    check(len(val)==1312 and not {p.groups[i] for i in fit}.intersection(p.groups[i] for i in val),'Overlap')
    m=dict(public=p.public,script=sha(Path(__file__)),parent=sha(Path(parent.__file__)),
           fit=512,val=len(val),fit_sha=object_sha256(fit),val_sha=object_sha256(val),test=False,
           feature_cache=False,ridge=.01,metrics=['raw','image_centered','within_cell'],depth=[3,7,12],
           criterion='overall raw cosine >= .85 and raw gain >= .08; also require positive centered gain')
    m['identity']=object_sha256(m); atomic(root/'manifest.json',m)
    loader=OrderedImages(p.ds,p.cfg,30,3,SEED)
    def stream(ids):
        names=[p.ds.samples[i].file_name for i in ids]; pos=0
        for b in loader.order(ids):
            n=check_batch_names([b],names,pos); pos+=n
            rgb=b['image'].cuda(non_blocking=True)
            x=mirror(p.mod.driver.encode(p.backbone,rgb,p.mod.source))
            y=p.mod.driver.encode(p.backbone,rgb.flip(-1),p.mod.source)
            yield x,y
            del x,y,rgb
        check(pos==len(ids),'Incomplete coverage')
    xx=torch.zeros(3,384,384,dtype=torch.float64,device='cuda'); xy=torch.zeros_like(xx)
    start=time.monotonic(); count=0
    for x,y in stream(fit):
        a,b=layers(x),layers(y); count+=a.size(1)
        xx+=a.transpose(1,2)@a; xy+=a.transpose(1,2)@b
        del a,b,x,y
    check(count==512*3600,'Fit patch count')
    t=solve(xx,xy,count); check(torch.isfinite(t).all(),'Nonfinite map')
    log(root,'fit',n=len(fit),seconds=time.monotonic()-start)
    rows=[]
    for x,y in stream(val):
        rows.append(compare(x,y,t).cpu().numpy())
        del x,y
    a=np.concatenate(rows); avg=a.mean(0,dtype=np.float64)
    check(a.shape==(1312,3,2,3) and np.isfinite(a).all() and digest_state(p.backbone.state_dict())==p.public,
          'Incomplete or nonfinite alignment')
    delta=avg[:,1]-avg[:,0]
    passed=bool(avg[0,1].mean()>=.85 and delta[0].mean()>=.08 and delta[1].mean()>0)
    digest=atomic_npz(root/'reflection.npz',matrix=t.cpu().numpy(),cosine=a,fit=np.array(fit),val=np.array(val))
    result=dict(identity=m['identity'],fit=len(fit),n=len(val),file=digest,raw_pass=passed,
                original=avg[:,0].tolist(),aligned=avg[:,1].tolist(),gain=delta.tolist(),
                avg_aligned=avg[:,1].mean(1).tolist(),avg_gain=delta.mean(1).tolist(),
                improved_fraction=(a[:,:,1]>a[:,:,0]).mean(0).tolist(),seconds=time.monotonic()-start)
    atomic(root/'COMPLETE.json',result)
    log(root,'complete',**result)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True); parser.add_argument('--mode',choices=['pilot'],required=True)
    args=parser.parse_args(); args.root.mkdir(exist_ok=False)
    run(args.root)
