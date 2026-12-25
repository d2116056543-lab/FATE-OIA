"""Test sparse evidence inside DINO, not a new final-score combiner. Frozen, no new fit."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from fate_oia.engine.ci26_base import (OrderedImages, atomic, digest_state, file_sha256, load, log,
    make_base, object_sha256, restore_task, seed_all, truth, task_state)
from fate_oia.engine.ci26_deploy import deploy, device_copy
from fate_oia.engine.ci27_data import data, load_plan
from fate_oia.engine.ci27_replay import atomic_npz
from fate_oia.engine.train_ci26 import source_id, shuffled, check_batch_names
from fate_oia.engine.train_ci27_screen import checked_heads

ARMS = ('full','coarse','first','planned','depth','live','shift_lock','shift_free')


def need(ok,msg):
    if not ok:
        raise ValueError(msg)


def blocks(x):
    b,n,d=x.shape
    need(n==3600,'Patch count')
    return x.reshape(b,9,5,16,5,d).transpose(2,3).reshape(b,144,25,d)


def linear(x):
    b,_,_,d=x.shape
    return x.reshape(b,9,16,5,5,d).transpose(2,3).reshape(b,3600,d)


def group_gather(x,i):
    return x[torch.arange(len(x),device=x.device)[:,None],i]


def top(x,n,exc=None):
    score=x if exc is None else x.scatter(1,exc,-torch.inf)
    return score.topk(n,1,sorted=True).indices


def sparse(h,idx,layers):
    # One representative for each unopened cell. Each opened cell REPLACES its
    # representative with 25 actual tokens; log mass preserves total key weight.
    b,_,d=h.shape
    k=idx.shape[1]
    keep=torch.ones((b,144),dtype=torch.bool,device=h.device).scatter_(1,idx,False)
    other=keep.nonzero()[:,1].view(b,144-k)
    cells=blocks(h[:,1:])
    unopened=group_gather(cells,other)
    avg=unopened.mean(2)
    raw=group_gather(cells,idx).reshape(b,k*25,d)
    x=torch.cat((h[:,:1],avg,raw),1)
    size=x.new_zeros((1,1,1,x.size(1)))
    size[:,:,:,1:145-k]=math.log(25)
    for block in layers:
        att=block.attn
        qkv=att.qkv(block.norm1(x)).reshape(b,len(x[0]),3,att.num_heads,d//att.num_heads)
        q,a,v=qkv.permute(2,0,3,1,4)
        z=F.scaled_dot_product_attention(q,a,v,attn_mask=size.to(q.dtype),dropout_p=0.,scale=att.scale)
        x=x+att.proj(z.transpose(1,2).reshape(b,x.shape[1],d))
        x=x+block.mlp(block.norm2(x))
    # The omitted tokens receive the common-context update, not an invented fine measurement.
    out=cells.clone()
    rows=torch.arange(b,device=x.device)[:,None]
    out[rows,other]=unopened+(x[:,1:145-k]-avg).unsqueeze(2)
    out[rows,idx]=x[:,145-k:].reshape(b,k,25,d)
    return torch.cat((x[:,:1],linear(out)),1)


def utility(net,s3,s7,h):
    # Screen cells by the within-cell variation of the task attention's linearized
    # readout. Recompute after a partial pass. No test answers or learned cost cut.
    trunk=net.foundation.trunk
    state=net.foundation.dino.backbone.norm(h)[:,1:]
    x=(s3[:,1:]+s7[:,1:]+state)/3
    q=trunk.query_proj(trunk.label_queries)
    score=(q@trunk.key_proj(x).transpose(1,2)).float()/math.sqrt(x.shape[-1])
    score=blocks(score.transpose(1,2))
    mass=score.mean(2).softmax(1)
    dispersion=score.var(2,unbiased=False)
    spread=blocks(state).float().var(2,unbiased=False).mean(2)
    value=mass*((dispersion+1.e-6)*spread[:,:,None]).sqrt()
    return .5*(value[:,:,:4].mean(2)+value[:,:,4:].mean(2))


def readout(net,s3,s7,h):
    d=net.foundation.dino
    s11=d.backbone.norm(h)
    layers=(s3,s7,s11)
    p=torch.stack([s[:,1:] for s in layers],1)
    cls=torch.stack([s[:,0] for s in layers],1)
    field=dict(patch_tokens_by_layer=p,cls_tokens_by_layer=cls,patch_tokens_last=p[:,-1],
               cls_token_last=cls[:,-1],grid_hw=d.grid_hw,original_tokens=d.original_tokens)
    out=net.decode_from_field(field,action_scale=1.,reason_scale=.6)
    return torch.cat((out['action_logits_final'],out['reason_logits_final']),1).float()


def panel(net,images,check):
    backbone=net.foundation.dino.backbone
    layers=backbone.blocks
    x=backbone.prepare_tokens(images)
    for j in range(7):
        x=layers[j](x)
        if j==2:
            s3=backbone.norm(x)
    s7=backbone.norm(x)
    if check:
        need(torch.equal(linear(blocks(x[:,1:])),x[:,1:]),'Cell order')
        # On identical tokens, a single representative must have the same integral
        # as 25 identical keys, up to autocast roundoff. Also test its identity path.
        sel=torch.arange(5,device=x.device)[None].expand(len(x),5)
        need(torch.equal(x,sparse(x,sel,[])),'Null update changed tokens')
    def value(h):
        return utility(net,s3,s7,h)
    def read(h):
        return readout(net,s3,s7,h)
    def start(idx):
        return sparse(x,idx,layers[7:9])
    def finish(h,idx):
        return read(sparse(h,idx,layers[9:11]))
    all_h=x
    for j in range(7,11):
        all_h=layers[j](all_h)
    out={'full':read(all_h)}
    pre=value(x)
    i=top(pre,5)
    empty=i[:,:0]
    plain=start(empty)
    out['coarse']=finish(plain,empty)
    mid=start(i)
    out['first']=finish(mid,i)
    plan=top(pre,5,i)
    depth=top(value(plain),5,i)
    live=top(value(mid),5,i)
    def join(first,second):
        both=torch.cat((first,second),1)
        need(torch.all(both.sort(1).values.diff(dim=1)>0),'Repeated address')
        return both
    out['planned']=finish(mid,join(i,plan))
    out['depth']=finish(mid,join(i,depth))
    out['live']=finish(mid,join(i,live))
    # Same image, disjoint first locations; the locked contrast keeps real second reads.
    swap=top(-pre,5,join(i,live))
    displaced=start(swap)
    free=top(value(displaced),5,swap)
    out['shift_lock']=finish(displaced,join(swap,live))
    out['shift_free']=finish(displaced,join(swap,free))
    addr=torch.stack([i,plan,depth,live,swap,free],1)
    need(tuple(out)==ARMS,'Conditions')
    return out,addr


@torch.no_grad()
def run(root,smoke,resume):
    cfg,opt,ds,_=data()
    scan=Path('../ci27_scan01/data.json')
    score_dir=Path('../ci28_scores01')
    m=json.loads((score_dir/'manifest.json').read_bytes())
    ref=score_dir/'outer.npz'
    need(m['source']==source_id() and m['scan']==file_sha256(scan) and
         file_sha256(ref)==json.loads((score_dir/'COMPLETE.json').read_bytes())['files']['outer'],'Archive')
    g,ids=load_plan(scan,ds)
    heads,prev=checked_heads(Path('../ci27_screen01'),scan,g,ids,False)
    h=heads[4]
    need(prev['identity']==m['primary'],'Wrong head')
    dep=load(Path('../ci27_reader01/calibration_4.pth'))['dep']
    need(dep['hash']==digest_state({k:v for k,v in dep.items() if k!='hash'}),'Changed decoder')
    spec=dict(script=file_sha256(Path(__file__)),source=source_id(),primary=m['primary'],decoder=dep['hash'],
          seed=282041,smoke=smoke,scan=m['scan'],test=False,cache=False,archive=file_sha256(ref),batch=15,
          arms=ARMS,first=5,second=5,depths=[7,9,11],token_counts=[145,265,385],fit=False)
    identity=object_sha256(spec)
    if resume:
        need(json.loads((root/'manifest.json').read_bytes())['identity']==identity and not (root/'COMPLETE.json').exists(),
             'Cannot resume')
    else:
        atomic(root/'manifest.json',dict(identity=identity,**spec))
    log(root,'start',n=0)
    seed_all(spec['seed'])
    net=make_base(cfg,opt).eval().requires_grad_(False)
    restore_task(net,h['task'])
    need(digest_state(task_state(net))==digest_state(h['task']),'Weight drift')
    d=device_copy(dep)
    with np.load(ref,allow_pickle=False) as z:
        names,y,idx,p0,tau=[z[k] for k in ('names','y','idx','p','tau')]
    need(idx.tolist()==shuffled(h['held'],23275) and np.array_equal(tau,dep['tau'].numpy()),'Rows')
    N=15 if smoke else 3124
    images=OrderedImages(ds,cfg,15,3,spec['seed'])
    shards=[]
    for begin in range(0,N,450):
        end=min(begin+450,N)
        path=root/('shard_%d.npz'%begin)
        done=root/('shard_%d.json'%begin)
        if resume and done.exists():
            info=json.loads(done.read_bytes())
            need(info['identity']==identity and info['sha']==file_sha256(path),'Partial output changed')
        else:
            pos=begin
            rows={}
            for batch in images.order(idx[begin:end].tolist()):
                n=check_batch_names([batch],names.tolist(),pos)
                need(np.array_equal(y[pos:pos+n],truth(batch).bool().numpy()),'Label drift')
                x=batch['image'].cuda(non_blocking=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    flip,mirror=panel(net,x.flip(-1),pos==0)
                    orig,addr=panel(net,x,False)
                results={k:deploy(orig[k],flip[k][:,[0,1,3,2]],d) for k in ARMS}
                need(np.array_equal(results['full'].cpu().numpy(),p0[pos:pos+n]),'Nonidentical full control at '+str(pos))
                for k,v in dict(results,addr=addr,mirror=mirror).items():
                    need(torch.isfinite(v).all(),k)
                    rows.setdefault(k,[]).append(v.cpu().numpy())
                pos+=n
                if pos==15 or pos%150==0 or pos==N:
                    log(root,'paired',n=pos,peak_mib=torch.cuda.max_memory_reserved()//2**20)
            need(pos==end,'Shard incomplete')
            sha=atomic_npz(path,**{k:np.concatenate(v) for k,v in rows.items()})
            atomic(done,dict(identity=identity,sha=sha))
        with np.load(path,allow_pickle=False) as z:
            shards.append({k:z[k] for k in z.files})
    rows={k:np.concatenate([z[k] for z in shards]) for k in shards[0]}
    need(np.array_equal(rows['full'],p0[:N]),'Unverified paired control')
    sha=atomic_npz(root/'routes.npz',**rows,names=names[:N],idx=idx[:N],y=y[:N],tau=tau)
    atomic(root/'COMPLETE.json',dict(identity=identity,n=N,test=False,files={'routes':sha},smoke=smoke))
    log(root,'complete',n=N,sha=sha)


if __name__=='__main__':
    import msvcrt
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    args.root.mkdir(exist_ok=args.resume)
    with (args.root/'lock').open('a+b') as f:
        f.seek(0)
        msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        run(**vars(args))
