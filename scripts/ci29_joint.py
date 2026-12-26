"""Train a fresh field once and paired, gradient-isolated readers from the first local update."""
import argparse
import copy
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

import ci29_parent as parent
import ci29_parity as parity
import ci29_prototype as proto
from ci29_parent import SEED,check,sha,read


def reflection(p):
    from fate_oia.engine.ci26_base import object_sha256
    from fate_oia.engine.train_ci26 import shuffled
    folder=Path('../ci29_parity01'); m=read(folder/'manifest.json'); r=read(folder/'COMPLETE.json')
    check(m['identity']==r['identity']==object_sha256({k:v for k,v in m.items() if k!='identity'}) and
          m['public']==p.public and m['script']==sha(Path(parity.__file__)) and m['test'] is False and
          m['fit_sha']==object_sha256(shuffled(p.fit,SEED+70)[:512]) and m['val_sha']==object_sha256(p.cal) and
          sha(folder/'reflection.npz')==r['file'],'Wrong alignment fit')
    with np.load(folder/'reflection.npz',allow_pickle=False) as a:
        check(a['fit'].tolist()==shuffled(p.fit,SEED+70)[:512] and a['val'].tolist()==p.cal,'Source mismatch')
        avg=a['cosine'].mean((0,3),dtype=float); delta=avg[:,1]-avg[:,0]
        check(np.allclose(delta,r['avg_gain']) and np.allclose(avg[:,1],r['avg_aligned']),'Parity audit')
        ok=bool(avg[0,1]>=.85 and delta[0]>=.08 and delta[1]>0)
        check(ok==r['raw_pass'],'Selection mismatch')
        return (torch.tensor(a['matrix'],device='cuda') if ok else None),r['file']


def build(p,matrix):
    from fate_oia.engine.ci26_base import seed_all
    m=p.mod
    y=torch.tensor([p.ds.samples[i].action+p.ds.samples[i].reason for i in p.fit],dtype=torch.float32)
    prior=(y.sum(0)+1)/(len(y)+2)
    counts=torch.bincount((y[:,:4]@(2.**torch.arange(4))).long(),minlength=16)+1
    seed_all(SEED)
    field=m.addon.build(m.exchange,None,prior,counts/counts.sum(),m.source.polarities())['route']['field']
    local=m.reader.build(field,m.bass)['local']
    nets=nn.ModuleDict({'field':field,'base':local})
    arms=['concept','untied','anonymous']+(['identity'] if matrix is not None else [])
    for arm in arms:
        torch.manual_seed(SEED+501)
        nets[arm]=proto.Reader(local,arm)
    return nets.cuda(),arms


def fresh(p,net,arms,raw,y,t,steps,optimizer,matrix):
    d,ex,sr=p.mod.addon,p.mod.exchange,p.mod.reader
    field=net['field']; local=net['base']
    lr=p.mod.full.learning_rate(t,steps)
    optimizer.param_groups[0]['lr']=lr
    optimizer.zero_grad(set_to_none=True)
    out=field(raw); x={k:v.detach() for k,v in out.items()}
    main=d.losses(out,y,local.prior)[0].mean()+.2*ex.ranking(out['z'],y)
    main.backward(); losses=[main.detach()]
    reason=[*field.r.parameters(),field.bias]; omit={id(q) for q in reason}
    groups=[[q for q in field.parameters() if id(q) not in omit],reason]
    if t>steps:
        z=sr.update(d,local,x,*sr.propose(local,raw,x['z']))
        cost=d.losses(z,y,local.prior)[0].mean()+.2*ex.ranking(z['z'],y,focus=x['z'])
        cost.backward(); losses.append(cost.detach())
        groups.extend([list(local.a.parameters()),list(local.r.parameters())])
        for name in arms:
            r=net[name]
            loss,aux,z=proto.step_loss(p,r,raw,x,y,matrix)
            if t==steps+1:
                leak=torch.autograd.grad(z['energy'].square().mean(),[r.named.side,r.local.r.proj.weight],
                                         allow_unused=True,retain_graph=True)
                check(all(q is None or not q.any() for q in leak),'Action labels leaked into predicate field')
            loss.backward(); losses.extend([loss.detach(),aux.detach()])
            if t==steps+1:
                for q in [r.named.side,r.visual.side,r.a_gate.weight,r.r_gate.weight,r.a_value.weight,r.r_value.weight]:
                    check(q.grad is not None and q.grad.norm()>0,'Inactive prototype path: '+name)
            groups.extend([[*r.local.a.parameters(),*r.visual.parameters(),*r.a_gate.parameters(),*r.a_value.parameters()],
                           [*r.local.r.parameters(),*r.named.parameters(),*r.r_gate.parameters(),*r.r_value.parameters()]])
    norms=[nn.utils.clip_grad_norm_(ps,1.,error_if_nonfinite=True) for ps in groups]
    before={k:v.detach().clone() for k,v in probes(net,arms).items()} if t in (1,steps+1) else {}
    optimizer.step()
    if before:
        for k,v in probes(net,arms).items():
            check((not torch.equal(before[k],v))==(k=='global' or t>steps),'Update mismatch: '+k)
        update_counts(net,arms,optimizer,t,steps)
    return torch.stack(losses+norms).detach(),lr


def probes(net,arms):
    q={'global':net['field'].bias,'base_a':net['base'].a.key.weight,'base_r':net['base'].r.key.weight}
    for k in arms:
        v=net[k]
        q.update({k+'_named':v.named.side,k+'_visual':v.visual.side,k+'_a':v.a_gate.weight,k+'_r':v.r_gate.weight})
    return q


def update_counts(net,arms,optimizer,t,steps):
    result={}
    for k,v in probes(net,arms).items():
        count=int(optimizer.state.get(v,{}).get('step',0))
        check(count==(t if k=='global' else max(0,t-steps)),'Optimizer step drift: '+k)
        result[k]=count
    return result


@torch.no_grad()
def infer(p,net,arms,raw,matrix):
    sr=p.mod.reader; d=p.mod.addon; x=net['field'](raw); h=net['base']
    base=sr.update(d,h,x,*sr.propose(h,raw,x['z']))['z']
    result={'base':base}
    for key in arms:
        r=net[key]; parts=r.maps(raw,matrix)
        result[key]=r.predict(d,x,parts)['z']
        if key=='concept':
            for k in ('off','wrong','shift'):
                result[k]=r.predict(d,x,parts,k)['z']
            result['status']=parts[-1][:,:,0]-parts[-1][:,:,1]
    return result


@torch.no_grad()
def evaluate(p,root,net,arms,matrix):
    from fate_oia.engine.ci26_base import OrderedImages,log,truth
    from fate_oia.engine.ci26_deploy import metrics
    from fate_oia.engine.train_ci26 import check_batch_names
    from fate_oia.engine.ci27_replay import atomic_npz
    data=OrderedImages(p.eval_ds,p.cfg,30,3,SEED+1); rows={}; pos=0
    for b in data.order(p.outer):
        n=check_batch_names([b],p.names,pos)
        check(np.array_equal(truth(b).numpy(),p.y[pos:pos+n]),'Eval labels')
        rgb=b['image'].cuda(non_blocking=True)
        for prefix,img in [('',rgb),('flip_',rgb.flip(-1))]:
            raw=p.mod.driver.encode(p.backbone,img,p.mod.source)
            pred=infer(p,net,arms,raw,matrix)
            for key,v in pred.items():
                if prefix and key=='status':
                    continue
                rows.setdefault(prefix+key,[]).append((v[:,:4] if prefix else v).cpu().numpy())
            del raw
        pos+=n
        if pos%900==0 or pos==len(p.outer):
            log(root,'evaluation',n=pos)
    a={k:np.concatenate(v) for k,v in rows.items()}
    check(pos==len(p.outer) and all(np.isfinite(x).all() and len(x)==pos for x in a.values()),'Incomplete eval')
    a.update(names=np.array(p.names),y=p.y,tau=p.tau)
    scores={}
    for k in ['base',*arms,'off','wrong','shift']:
        probs=p.mod.full.probabilities(a[k],a['flip_'+k])
        q=metrics(p.y,probs>=p.tau);scores[k]=[q[j] for j in p.mod.full.METRICS]
        log(root,'score',arm=k,scores=scores[k])
    return scores,atomic_npz(root/'pred.npz',**a)


def run(root,resume):
    from fate_oia.engine.ci26_base import OrderedImages,atomic,load,log,truth,object_sha256,digest_state
    from fate_oia.engine.train_ci26 import check_batch_names,shuffled,verify_space
    p=parent.prepare('pilot'); mtx,reflect=reflection(p)
    # Parent is an immutable comparison archive, never a source of learned task parameters.
    del p.net
    net,arms=build(p,mtx); steps=math.ceil(len(p.fit)/30); epochs=4
    design=dict(epochs=epochs,seed=SEED,batch=30,lr=.00075,wd=.03,aux=.12,primary='concept',
                arms=['base',*arms,'off','wrong','shift'],feature_cache=False,local_start=2,
                paired_fresh=True,channel_reflection=mtx is not None,reflection=reflect,
                train='one shared global field, all local readers trained from matched initialization, no SWA')
    m=dict(mode='pilot',test=False,independent_test=False,fit=len(p.fit),held=len(p.outer),fit_sha=object_sha256(p.fit),
           eval_sha=object_sha256(p.outer),reference=p.ref,steps=epochs*steps,public=p.public,
           design=design,source={f.name:sha(f) for f in sorted(Path(__file__).parent.glob('ci29_*.py'))},
           params={k:sum(q.numel() for q in h.parameters() if q.requires_grad) for k,h in net.items()},
           initial=digest_state(net.state_dict()),tau=p.tau.tolist())
    m['identity']=object_sha256(m); last=root/'resume.pth'; start=0
    opt=torch.optim.AdamW([q for q in net.parameters() if q.requires_grad],lr=.00075,weight_decay=.03)
    if resume:
        check(read(root/'manifest.json')==m and not (root/'COMPLETE.json').exists(),'Resume identity')
        if last.exists():
            ck=load(last); check(ck['identity']==m['identity'] and 0<ck['step']<=m['steps'],'Journal')
            start=ck['step']; net.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);del ck
    else:
        atomic(root/'manifest.json',m)
    log(root,'start',n=len(p.fit),arms=arms,start=start,params=m['params'],free=verify_space(root,p.opt))
    loader=OrderedImages(p.ds,p.cfg,30,4,SEED)
    for ep in range(start//steps,epochs):
        ids=shuffled(p.fit,SEED+ep+1); names=[p.ds.samples[i].file_name for i in ids]
        skip=max(0,start-ep*steps);pos=skip*30
        for j,b in enumerate(loader.order(ids[pos:]),skip):
            n=check_batch_names([b],names,pos); t=ep*steps+j+1
            raw=p.mod.driver.encode(p.backbone,b['image'].cuda(non_blocking=True),p.mod.source)
            diag,lr=fresh(p,net,arms,raw,truth(b).cuda(),t,steps,opt,mtx);pos+=n;del raw
            if j%90==0 or pos==len(ids):
                check(torch.isfinite(diag).all(),'Nonfinite training')
                log(root,'update',step=t,epoch=ep+1,n=pos,lr=lr,values=diag.tolist(),peak_mib=torch.cuda.max_memory_reserved()//2**20)
            if pos==len(ids):
                log(root,'coverage',step=t,epoch=ep+1,n=pos,order=object_sha256(ids),
                    updates=update_counts(net,arms,opt,t,steps),weights=digest_state(net.state_dict()))
            if t==1 or t%150==0 or pos==len(ids):
                verify_space(root,p.opt)
                atomic(last,dict(identity=m['identity'],step=t,model=net.state_dict(),optimizer=opt.state_dict()))
        check(pos==len(ids),'Incomplete epoch')
    del loader
    ck=load(last);check(ck['step']==m['steps'] and digest_state(ck['model'])==digest_state(net.state_dict()),'Journal replay')
    net.load_state_dict(ck['model']);del ck
    scores,h=evaluate(p,root,net.eval(),arms,mtx)
    check(digest_state(p.backbone.state_dict())==p.public,'Backbone changed')
    atomic(root/'COMPLETE.json',dict(identity=m['identity'],n=len(p.outer),steps=m['steps'],scores=scores,
           files={'pred.npz':h,'resume.pth':sha(last)},exact=True,exact_scope='fresh pilot checkpoint and paired RGB, not parent logits'))
    log(root,'complete',n=len(p.outer),steps=m['steps'],scores=scores['concept'])


if __name__=='__main__':
    import msvcrt
    from fate_oia.engine.ci26_base import log
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--mode',choices=['pilot'],required=True);ap.add_argument('--resume',action='store_true')
    args=ap.parse_args();args.root.mkdir(exist_ok=args.resume)
    with (args.root/'lock').open('a+b') as lock:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            run(args.root,args.resume)
        except Exception as e:
            log(args.root,'failed',error=type(e).__name__,reason=str(e)[:550]);raise
