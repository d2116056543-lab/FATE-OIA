"""Four source-disjoint SplitRead heads share only one frozen RGB encoder pass."""
import argparse
import hashlib
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
import ci29_parent as parent
from ci29_parent import check, SEED, sha

EPOCHS=3


def folds(groups,ids):
    order=sorted({groups[i] for i in ids},key=lambda k:hashlib.sha256(('ci29-v1:'+str(k)).encode()).hexdigest())
    mapping={k:i%4 for i,k in enumerate(order)}
    f=np.full(len(groups),-1,dtype=np.int64)
    f[ids]=[mapping[groups[i]] for i in ids]
    for j in range(4):
        a,b=[{groups[i] for i in ids if (f[i]==j)==flag} for flag in (True,False)]
        check(a and b and not a.intersection(b),'Source overlap')
    return f


def build(p,f):
    m=p.mod
    heads=[]
    for j in range(4):
        # Even priors and joint state counts must exclude the held sources.
        ids=[i for i in p.fit if f[i]!=j]
        y=torch.tensor([p.ds.samples[i].action+p.ds.samples[i].reason for i in ids],dtype=torch.float32)
        prior=(y.sum(0)+1)/(len(y)+2)
        counts=torch.bincount((y[:,:4]@(2.**torch.arange(4))).long(),minlength=16)+1
        torch.manual_seed(SEED)
        field=m.addon.build(m.exchange,None,prior,counts/counts.sum(),m.source.polarities())['route']['field']
        heads.append(m.reader.build(field,m.bass))
    return nn.ModuleList(heads).cuda()


def fit(p,h,optimizer,raw,y,epoch,t,steps):
    d=p.mod.addon; ex=p.mod.exchange; sr=p.mod.reader; local=h['local']
    ratio=t/steps
    lr=.00075*min(1.,ratio/.28)*(.55+.45*math.cos(math.pi*max(0.,ratio-.28)/(EPOCHS-.28)))
    optimizer.param_groups[0]['lr']=lr
    optimizer.zero_grad(set_to_none=True)
    glob=h['field'](raw)
    x={k:v.detach() for k,v in glob.items()}
    loss=d.losses(glob,y,local.prior)[0].mean()+.2*ex.ranking(glob['z'],y)
    if epoch>1:
        pred=sr.update(d,local,x,*sr.propose(local,raw,x['z']))
        loss=loss+d.losses(pred,y,local.prior)[0].mean()+.2*ex.ranking(pred['z'],y,focus=x['z'])
    loss.backward()
    reason=[*h['field'].r.parameters(),h['field'].bias]; omit={id(q) for q in reason}
    for params in (reason,[q for q in h['field'].parameters() if id(q) not in omit],local.a.parameters(),local.r.parameters()):
        nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
    optimizer.step()
    return loss.detach()


@torch.no_grad()
def score(p,h,raw):
    x=h['field'](raw); sr=p.mod.reader; loc=h['local']
    y=sr.update(p.mod.addon,loc,x,*sr.propose(loc,raw,x['z']))
    return torch.cat((y['z'],y['energy']),1)


def run(root,mode,resume):
    from fate_oia.engine.ci26_base import OrderedImages,atomic,log,truth,object_sha256,digest_state,load
    from fate_oia.engine.train_ci26 import check_batch_names,shuffled,verify_space
    from fate_oia.engine.ci27_replay import atomic_npz
    p=parent.prepare(mode); f=folds(p.groups,p.fit)
    heads=build(p,f); steps=math.ceil(len(p.fit)/30)
    opts=[torch.optim.AdamW([w for w in h.parameters() if w.requires_grad],lr=.00075,weight_decay=.03) for h in heads]
    sizes=np.bincount(f[p.fit],minlength=4)
    m=dict(script=sha(Path(__file__)),parent_script=sha(Path(parent.__file__)),mode=mode,public=p.public,seed=SEED,
           fold_counts=sizes.tolist(),fit=len(p.fit),fit_sha=object_sha256(p.fit),fold_sha=object_sha256(f.tolist()),
           initial=digest_state(heads.state_dict()),epochs=EPOCHS,steps=steps*EPOCHS,test_labels_used=False,
           description='OOF and matched seen logits only, 4 separate task heads, shared frozen encoder, source-disjoint')
    m['identity']=object_sha256(m); start=0; last=root/'resume.pth'
    if resume:
        check(parent.read(root/'manifest.json')==m and not (root/'COMPLETE.json').exists(),'Resume mismatch')
        if last.exists():
            ck=load(last);check(ck['identity']==m['identity'],'Foreign journal');start=ck['step']
            heads.load_state_dict(ck['model'])
            for opt,v in zip(opts,ck['optim']):
                opt.load_state_dict(v)
            del ck
    else:
        atomic(root/'manifest.json',m)
    loader=OrderedImages(p.ds,p.cfg,30,4,SEED)
    log(root,'start',n=len(p.fit),fold_counts=m['fold_counts'],start=start,free=verify_space(root,p.opt))
    for epoch in range(1+start//steps,EPOCHS+1):
        order=shuffled(p.fit,SEED+epoch)
        names=[p.ds.samples[i].file_name for i in order]
        skip=max(0,start-(epoch-1)*steps); pos=skip*30
        coverage=pos-np.bincount(f[order[:pos]],minlength=4)
        for j,batch in enumerate(loader.order(order[pos:]),skip):
            n=check_batch_names([batch],names,pos); t=(epoch-1)*steps+j+1
            raw=p.mod.driver.encode(p.backbone,batch['image'].cuda(non_blocking=True),p.mod.source)
            y=truth(batch).cuda(); fold=f[order[pos:pos+n]]
            check((fold>=0).all(),'Outside training fold')
            losses=[]
            for k,h in enumerate(heads):
                ids=np.flatnonzero(fold!=k)
                if not len(ids):
                    continue
                use=torch.as_tensor(ids,device='cuda')
                losses.append(fit(p,h,opts[k],raw[use],y[use],epoch,t,steps))
                coverage[k]+=len(ids)
            pos+=n
            if j%90==0 or pos==len(order):
                log(root,'update',epoch=epoch,step=t,n=pos,loss=torch.stack(losses).tolist(),
                    peak_mib=torch.cuda.max_memory_reserved()//2**20)
            if pos==len(order):
                check(np.array_equal(coverage,len(order)-sizes),'Fold membership counts')
                log(root,'coverage',epoch=epoch,order=object_sha256(order),per_head=coverage.tolist(),n=pos)
            if t==1 or t%140==0 or pos==len(order):
                verify_space(root,p.opt)
                atomic(last,dict(identity=m['identity'],step=t,model=heads.state_dict(),optim=[o.state_dict() for o in opts]))
            del raw
        check(pos==len(order),'Incomplete coverage')
    heads.eval(); names=[p.ds.samples[i].file_name for i in p.fit]
    result=[];pos=0
    with torch.no_grad():
        for batch in loader.order(p.fit):
            n=check_batch_names([batch],names,pos)
            raw=p.mod.driver.encode(p.backbone,batch['image'].cuda(non_blocking=True),p.mod.source)
            ix=torch.tensor(f[p.fit[pos:pos+n]],device='cuda'); ai=torch.arange(n,device='cuda')
            by_head=torch.stack([score(p,h,raw) for h in heads],1)
            result.append(torch.stack((by_head[ai,ix],by_head[ai,(ix+1)%4]),1).cpu().numpy())
            pos+=n
            if pos%3000==0 or pos==len(p.fit):
                log(root,'score',n=pos)
    values=np.concatenate(result)
    check(values.shape==(len(p.fit),2,41) and np.isfinite(values).all() and
          digest_state(p.backbone.state_dict())==p.public,'OOF predictions')
    y=np.asarray([p.ds.samples[i].action+p.ds.samples[i].reason for i in p.fit],bool)
    diag={}
    for k,key in enumerate(('held','seen')):
        logits=values[:,k,:25].astype(float)
        pred=logits>=np.log(p.tau/(1.-p.tau))
        diag[key]=dict(error=(pred!=y).sum(0).tolist(),nll=(np.logaddexp(0,logits)-y*logits).mean(0).tolist())
    h=atomic_npz(root/'oof.npz',names=np.asarray(names),idx=np.asarray(p.fit),fold=f[p.fit],values=values)
    atomic(root/'COMPLETE.json',dict(identity=m['identity'],file=h,n=pos,steps=m['steps'],heads=digest_state(heads.state_dict()),
                                   statistics=diag,checkpoint=sha(last)))
    log(root,'complete',n=pos,errors={k:[sum(v['error'][:4]),sum(v['error'][4:])] for k,v in diag.items()})


if __name__=='__main__':
    import msvcrt
    from fate_oia.engine.ci26_base import log
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--mode',choices=('pilot','full'),required=True)
    parser.add_argument('--resume',action='store_true'); args=parser.parse_args()
    args.root.mkdir(exist_ok=args.resume)
    with (args.root/'lock').open('a+b') as lock:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            run(args.root,args.mode,args.resume)
        except Exception as exc:
            log(args.root,'failed',error=type(exc).__name__,reason=str(exc)[:550]);raise
