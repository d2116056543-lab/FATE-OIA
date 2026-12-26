"""Paired RGB screening only; each arm is independently initialized, optimized and scored."""
import argparse
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

import ci29_parent as parent
from ci29_parent import check,read,sha,SEED
import ci30_audit as audit
import ci30_predicate as dec
import ci33_witness as study
from ci33_trial import encode,STEPS,TOTAL


def train(root,p,nets,meta,resume):
    from fate_oia.engine.ci26_base import OrderedImages,atomic,digest_state,load,log,truth,object_sha256
    from fate_oia.engine.train_ci26 import check_batch_names,shuffled,verify_space
    opt=torch.optim.AdamW(nets.parameters(),lr=.00075,weight_decay=.03)
    loader=OrderedImages(p.ds,p.cfg,30,4,SEED)
    group_ids=np.unique(p.groups,return_inverse=True)[1].reshape(-1)
    path=root/'last.pth';start=0;counts=torch.zeros(25,device='cuda',dtype=torch.float64)
    if resume and path.exists():
        ck=load(path);start=ck['step'];check(ck['identity']==meta['identity'] and 0<start<=TOTAL,'Bad resume')
        nets.load_state_dict(ck['nets']);opt.load_state_dict(ck['opt']);counts.copy_(ck['counts']);del ck
        log(root,'resume',step=start)
    for e in range(start//STEPS,4):
        order=shuffled(p.fit,SEED+e+1);names=[p.ds.samples[i].file_name for i in order]
        check(len(set(order))==len(order)==11646 and not set(names)&set(p.names),'Fit overlap')
        offset=max(0,start-e*STEPS);pos=offset*30;nets.train()
        for j,b in enumerate(loader.order(order[pos:]),offset):
            n=check_batch_names([b],names,pos);t=e*STEPS+j+1
            y=truth(b).cuda();grp=torch.as_tensor(group_ids[order[pos:pos+n]],device='cuda').repeat(2)
            y=torch.cat((y,y[:,study.dual.FLIP]));raw=encode(p,b['image'].cuda(non_blocking=True))
            progress=t/TOTAL;lr=.00075*min(1.,progress/.08)*(.55+.45*math.cos(math.pi*max(0.,progress-.08)/.92))
            opt.param_groups[0]['lr']=lr;opt.zero_grad(set_to_none=True);rows=[];diag={}
            for arm,h in nets.items():
                loss,info,pairs=study.objective(p,h,raw,y,grp,arm,e>0,t==STEPS+1)
                loss.backward()
                if info:diag[arm]=info
                if e>0 and arm=='paired':counts+=pairs
                f=h['field'];r=[*f.r.parameters(),f.bias];skip={id(a) for a in r}
                blocks=[[a for a in f.parameters() if id(a) not in skip],r]
                if e>0:blocks.append(list(h['detail'].parameters()))
                norms=[nn.utils.clip_grad_norm_(a,1.,error_if_nonfinite=True) for a in blocks]
                rows.append(torch.stack([loss.detach(),torch.stack(norms).max()]))
            if diag:atomic(root/'gradients.json',diag);log(root,'gradients',checked=list(diag),step=t)
            opt.step();pos+=n;del raw
            if t in (1,STEPS+1) or t%50==0 or pos==len(order):
                out=torch.stack(rows);check(e>0 or len(set(out[:,0].tolist()))==1,'Warmup mismatch')
                log(root,'update',epoch=e+1,n=pos,step=t,objective=out[:,0].tolist(),lr=lr,
                    max_norm=float(out[:,1].max()),peak_mib=torch.cuda.max_memory_reserved()//2**20)
            if t%100==0 or pos==len(order):
                verify_space(root,p.opt)
                atomic(path,dict(identity=meta['identity'],step=t,nets=nets.state_dict(),opt=opt.state_dict(),counts=counts))
        check(pos==len(order),'Partial epoch')
        log(root,'coverage',epoch=e+1,n=pos,step=t,order=object_sha256(order),pairs=counts.tolist())
    ck=load(path);check(ck['step']==TOTAL and digest_state(ck['nets'])==digest_state(nets.state_dict()),'Checkpoint')
    nets.load_state_dict(ck['nets']);check(counts.min()>0,'No training pairs')


@torch.no_grad()
def evaluate(root,p,nets):
    from fate_oia.engine.ci26_base import OrderedImages,log,truth
    from fate_oia.engine.train_ci26 import check_batch_names
    from fate_oia.engine.ci27_replay import atomic_npz
    loader=OrderedImages(p.eval_ds,p.cfg,30,3,SEED+1);nets.eval();pos=0;rows={}
    for b in loader.order(p.outer):
        n=check_batch_names([b],p.names,pos);check(np.array_equal(p.y[pos:pos+n],truth(b).numpy()),'Label order')
        raw=encode(p,b['image'].cuda(non_blocking=True))
        for k,h in nets.items():
            field,local,aux,z,both=study.predict(p.mod,h,raw,k)
            values={k:z,k+'_both':both}
            if k=='paired':
                for mode in ('pooled','no_cond','no_visual','misroute'):
                    values[k+'_'+mode]=study.predict(p.mod,h,raw,k,mode)[3]
                values['paired_native']=local['z'];values['paired_flip']=local['z'].roll(n,0)
            for key,q in values.items():rows.setdefault(key,[]).append(q[:n].cpu().numpy())
        pos+=n;del raw
        if pos==n or pos%900==0 or pos==len(p.outer):log(root,'eval',n=pos)
    check(pos==len(p.outer)==3124,'Incomplete eval')
    y=p.y.astype(bool);table={};out={k:np.concatenate(v) for k,v in rows.items()}
    for k,q in out.items():
        check(q.shape==(pos,25) and np.isfinite(q).all(),'Bad logits')
        if k in ('paired_native','paired_flip'):continue
        prob=dec.sigmoid(q);table[k]=audit.evaluate(y,prob>=p.tau,prob,dec.sigmoid(out['plain'])>=p.tau)
    f=nets['paired']['field'];edges=(f.signs*torch.nn.functional.softplus(f.factor)).cpu().numpy()
    prior=f.prior.cpu().numpy()
    ref=dec.signed_readout(out['paired_native'],out['paired_flip'],edges,prior,mode='no_a')
    check(np.max(abs(ref-out['paired']))<1.e-5,'Deployment discrepancy')
    digest=atomic_npz(root/'pred.npz',names=np.asarray(p.names),y=y,tau=p.tau,edges=edges,prior=prior,**out)
    return table,digest


def run(root,resume,smoke):
    from fate_oia.engine.ci26_base import OrderedImages,atomic,log,digest_state,truth,object_sha256
    from fate_oia.engine.train_ci26 import verify_space
    p=parent.prepare('pilot');nets=study.fresh(p)
    check(len({digest_state(h.state_dict()) for h in nets.values()})==1,'Unpaired initialization')
    check(not set(np.asarray(p.groups)[p.fit])&set(np.asarray(p.groups)[p.outer]),'Source overlap')
    meta=dict(plan=study.PLAN,owners=study.OWNER,wrong=study.SHAM,arms=list(study.ARMS),primary='paired',
              seed=SEED,source={f.name:sha(f) for f in sorted(Path(__file__).parent.glob('*.py'))},frozen=p.public,
              uses_test=False,feature_cache=False,task_init='fresh',initial=digest_state(nets.state_dict()),
              split=[object_sha256(s) for s in (p.fit,p.cal,p.outer)],tau=p.tau.tolist(),
              params={k:sum(v.numel() for v in h.parameters() if v.requires_grad) for k,h in nets.items()})
    meta['identity']=object_sha256(meta)
    if smoke:
        b=next(iter(OrderedImages(p.ds,p.cfg,30,1,SEED).order(p.fit[:30])))
        raw=encode(p,b['image'].cuda());y=truth(b).cuda();y=torch.cat((y,y[:,study.dual.FLIP]))
        groups=torch.as_tensor(np.unique(np.asarray(p.groups)[p.fit[:30]],return_inverse=True)[1].reshape(-1),device='cuda').repeat(2)
        for arm,h in nets.items():
            loss,diag,_=study.objective(p,h,raw,y,groups,arm,True,True);loss.backward()
            print('CHECK',arm,float(loss),diag,flush=True)
        print('SMOKE_OK',meta['identity'],meta['params'],torch.cuda.max_memory_reserved()//2**20,flush=True);return
    root.mkdir(exist_ok=resume);check(not (root/'COMPLETE.json').exists(),'Completed run')
    if resume:check(read(root/'manifest.json')==meta,'Changed run')
    else:atomic(root/'manifest.json',meta)
    log(root,'init',identity=meta['identity'],params=meta['params'],free_mib=verify_space(root,p.opt))
    train(root,p,nets,meta,resume);table,digest=evaluate(root,p,nets)
    check(digest_state(p.backbone.state_dict())==p.public and all(t.grad is None for t in p.backbone.parameters()),'Backbone changed')
    atomic(root/'COMPLETE.json',dict(identity=meta['identity'],exact=True,steps=TOTAL,n=len(p.outer),scores=table,
           checkpoint=sha(root/'last.pth'),trained={k:digest_state(h.state_dict()) for k,h in nets.items()},
           files={'gradients.json':sha(root/'gradients.json'),'pred.npz':digest}))
    log(root,'complete',primary=table['paired']['f1'],digest=digest)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--smoke',action='store_true');ap.add_argument('--resume',action='store_true')
    run(**vars(ap.parse_args()))
