"""Paired RGB adapter experiment. Parent, 25 cutoffs and the two-view rule are immutable."""
import argparse
import copy
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

import ci29_parent as parent
import ci29_relation as rel
from ci29_parent import check, SEED, sha


DESIGN=dict(epochs=2,batch=30,lr=.0008,weight_decay=.03,seed=SEED,feature_cache=False,
            fit='frozen task model + fresh weakly supervised adapters; no test fitting or checkpoint search',
            arms=['base','active','wrong','random','all','visual','energy','query'],
            primary='active',supervision='image-level reason labels only, not location ground truth',
            fusion='action raw logits .75 original + .25 mirror [0,1,3,2]; original reasons only')


def build(p):
    h=rel.Relations(p.net['local'],p.tau)
    other=copy.deepcopy(h); other.anonymous=True
    return nn.ModuleDict(dict(named=h,visual=other)).cuda()


def step(models,raw,x,z,y):
    losses=[]
    for model in models.values():
        plan=model.locate(raw,x)
        losses.append(model.loss(raw,x,z,y,plan))
    return torch.stack(losses)


@torch.no_grad()
def predict(p,models,raw,x,z,seed):
    h=models['named']; v=models['visual']
    plan=h.locate(raw,x); active=h.budget(plan)
    all_rows=torch.ones_like(active)
    rand=torch.rand(active.shape,generator=torch.Generator(device=z.device).manual_seed(seed),device=z.device)
    random=rand.argsort(1).argsort(1)<active.sum(1,keepdim=True)
    def read(model,locations,request,wrong=False):
        return model.read_cells(raw,locations,request,wrong)[0].sum(1)
    dr=read(h,plan,active)
    bad=read(h,plan,active,True)
    visual=v.locate(raw,x)
    alt=read(v,visual,active)
    full=read(h,plan,all_rows)
    sample=read(h,plan,random)
    def inject(delta,**kwargs):
        return rel.apply_delta(p,raw,x,delta,**kwargs)
    result=dict(base=z,active=inject(dr),wrong=inject(bad),random=inject(sample),all=inject(full),
                visual=inject(alt),energy=inject(dr,query=False),query=inject(dr,energy=False))
    check(torch.equal(inject(torch.zeros_like(dr)),z),'No-read invariance failed')
    check(torch.equal(active.sum(1),random.sum(1)) and active.sum(1).max()<=2,'Budget drift')
    check((dr*(1.-active.float()@h.edge.abs())==0).all(),'Unselected edge edited')
    check(torch.equal(result['active'][~active.any(1)],z[~active.any(1)]),'Unexecuted edit')
    result.update(mask=active,random_mask=random,dr=dr,utility=plan['policy'],
                  addr=plan['addr'].byte(),ctrl=plan['ctrl'].byte())
    return result


@torch.no_grad()
def evaluate(root,p,models,design,predictor):
    from fate_oia.engine.ci26_base import OrderedImages,log,truth
    from fate_oia.engine.ci26_deploy import metrics
    from fate_oia.engine.train_ci26 import check_batch_names
    from fate_oia.engine.ci27_replay import atomic_npz
    loader=OrderedImages(p.eval_ds,p.cfg,30,3,SEED+1)
    models.eval(); rows={}; pos=0
    for batch in loader.order(p.outer):
        size=check_batch_names([batch],p.names,pos); sl=slice(pos,pos+size)
        check(np.array_equal(truth(batch).numpy(),p.y[sl]),'Label order drift')
        rgb=batch['image'].cuda(non_blocking=True)
        for key,image in [('',rgb),('flip_',rgb.flip(-1))]:
            raw,x,z=parent.encode(p,image)
            if key=='' or p.mirror is not None:
                ref=p.native[sl] if not key else p.mirror[sl]
                check(np.array_equal(z[:,:ref.shape[1]].cpu().numpy(),ref),'Frozen RGB replay mismatch: '+key)
            out=predictor(p,models,raw,x,z,SEED+pos+(5000 if key else 0))
            for k,t in out.items():
                if key and k in design['arms']:
                    t=t[:,:4]
                rows.setdefault(key+k,[]).append(t.cpu().numpy())
            del raw,x,z,out
        pos+=size
        if pos%900==0 or pos==len(p.outer):
            log(root,'evaluation',n=pos,peak_mib=torch.cuda.max_memory_reserved()//2**20)
    check(pos==len(p.outer),'Incomplete evaluation')
    a={k:np.concatenate(v) for k,v in rows.items()}
    check(all(np.isfinite(q).all() and len(q)==pos for q in a.values()),'Nonfinite/incomplete evaluation')
    a.update(y=p.y,names=np.array(p.names),tau=p.tau)
    scores={}
    for k in design['arms']:
        prob=p.mod.full.probabilities(a[k],a['flip_'+k])
        q=metrics(a['y'],prob>=p.tau)
        scores[k]=[q[m] for m in p.mod.full.METRICS]
        log(root,'score',arm=k,n=pos,scores=scores[k])
    if p.mode=='full':
        check(scores['base']==[.7504095855744345,.7687891440501043,.48238364845706033,.6223926034502199],
              'Parent deployment drift')
    digest=atomic_npz(root/'pred.npz',**a)
    return scores,digest


def run(root,mode,resume,design=DESIGN,builder=build,objective=step,predictor=predict,
        prepare_inputs=None,clip=None):
    from fate_oia.engine.ci26_base import OrderedImages,atomic,log,truth,object_sha256,digest_state,load
    from fate_oia.engine.train_ci26 import check_batch_names,shuffled,verify_space
    p=parent.prepare(mode)
    if prepare_inputs is not None:
        design=dict(design,anchors=prepare_inputs(p))
    models=builder(p)
    opt=torch.optim.AdamW(models.parameters(),lr=design['lr'],weight_decay=design['weight_decay'])
    steps=math.ceil(len(p.fit)/30); total=steps*design['epochs']
    checkpoint=root/'resume.pth'
    source={q.name:sha(q) for q in sorted(Path(__file__).parent.glob('ci29_*.py'))}
    m=dict(mode=mode,design=design,fit=len(p.fit),held=len(p.outer),test=mode=='full',independent_test=False,
           fit_sha=object_sha256(p.fit),eval_sha=object_sha256(p.outer),parent=p.ck,reference=p.ref,steps=total,
           source=source,base_source=p.source,tau=p.tau.tolist(),public=p.public,params={k:sum(q.numel() for q in v.parameters())
           for k,v in models.items()},initial=digest_state(models.state_dict()),frozen=digest_state(p.net.state_dict()))
    m['identity']=object_sha256(m)
    start=0
    if resume:
        check(parent.read(root/'manifest.json')==m and not (root/'COMPLETE.json').exists(),'Resume incompatible')
        if checkpoint.exists():
            ck=load(checkpoint)
            check(ck['identity']==m['identity'] and 0<ck['step']<=total,'Resume step')
            models.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);start=ck['step']
            del ck
    else:
        atomic(root/'manifest.json',m)
    log(root,'start',mode=mode,n=len(p.fit),start=start,params=m['params'],free=verify_space(root,p.opt))
    loader=OrderedImages(p.ds,p.cfg,30,4,SEED)
    for ep in range(start//steps,design['epochs']):
        ids=shuffled(p.fit,SEED+ep+1)
        names=[p.ds.samples[i].file_name for i in ids]
        skip=max(0,start-ep*steps); pos=skip*30
        models.train()
        for j,batch in enumerate(loader.order(ids[pos:]),skip):
            size=check_batch_names([batch],names,pos)
            t=ep*steps+j+1
            lr=design['lr']*min(1.,t/30.)*(.6+.4*math.cos(math.pi*t/total))
            for group in opt.param_groups:
                group['lr']=lr
            opt.zero_grad(set_to_none=True)
            rgb=batch['image'].cuda(non_blocking=True)
            if prepare_inputs is None:
                raw,x,z=parent.encode(p,rgb)
                losses=objective(models,raw,x,z,truth(batch).cuda())
            else:
                raw=p.mod.driver.encode(p.backbone,rgb,p.mod.source)
                x=z=None
                losses=objective(p,models,raw,ids[pos:pos+size],truth(batch).cuda())
            losses.sum().backward()
            norms=[nn.utils.clip_grad_norm_(v.parameters(),1.,error_if_nonfinite=True) for v in models.values()] if clip is None else clip(models)
            if t==1:
                check(all(q.grad is None for q in p.net.parameters()),'Parent received gradient')
                report={k:float(q.grad.norm()) for k,q in models.named_parameters() if q.grad is not None}
                check(all(np.isfinite(v) for v in report.values()),'Invalid gradient')
                if design==DESIGN:
                    check(all(report['named.'+name]>0 for name in ('query.weight','keys.1.weight','proj.1.weight',
                          'state.weight','policy.2.weight','a.weight','b.weight','report.weight')), 'Inactive named path')
                atomic(root/'gradients.json',report)
            opt.step(); pos+=size
            if j%75==0 or pos==len(ids):
                log(root,'update',step=t,n=pos,epoch=ep+1,loss=losses.tolist(),lr=lr,grad=[float(q) for q in norms],
                    peak_mib=torch.cuda.max_memory_reserved()//2**20)
            if pos==len(ids):
                log(root,'coverage',epoch=ep+1,n=pos,order=object_sha256(ids),step=t)
            if t==1 or t%125==0 or pos==len(ids):
                verify_space(root,p.opt)
                atomic(checkpoint,dict(identity=m['identity'],model=models.state_dict(),optimizer=opt.state_dict(),step=t))
            del raw,x,z,losses
        check(pos==len(ids),'Missing training examples')
    del loader
    ck=load(checkpoint)
    check(ck['step']==total and digest_state(ck['model'])==digest_state(models.state_dict()),'Uncommitted parameters')
    models.load_state_dict(ck['model']);del ck
    atomic(root/'adapter.pth',dict(identity=m['identity'],parent=m['parent'],model=models.state_dict(),tau=m['tau']))
    scores,pred=evaluate(root,p,models,design,predictor)
    check(digest_state(p.net.state_dict())==m['frozen'] and digest_state(p.backbone.state_dict())==m['public'],
          'Base weights were changed')
    files={'pred.npz':pred,'adapter.pth':sha(root/'adapter.pth'),'gradients.json':sha(root/'gradients.json')}
    atomic(root/'COMPLETE.json',dict(identity=m['identity'],steps=total,n=len(p.outer),scores=scores,files=files,
           exact=True,exact_scope='frozen parent native + full-run mirror, and adapter checkpoint loaded before evaluation'))
    log(root,'complete',n=len(p.outer),steps=total,primary=design['primary'],scores=scores[design['primary']])


def main(**kwargs):
    import msvcrt
    from fate_oia.engine.ci26_base import log
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',required=True,type=Path)
    ap.add_argument('--mode',required=True,choices=('pilot','full'))
    ap.add_argument('--resume',action='store_true')
    args=ap.parse_args()
    args.root.mkdir(exist_ok=args.resume)
    with (args.root/'lock').open('a+b') as lock:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            run(args.root,args.mode,args.resume,**kwargs)
        except Exception as exc:
            log(args.root,'failed',error=type(exc).__name__,reason=str(exc)[:550]);raise


if __name__=='__main__':
    main()
