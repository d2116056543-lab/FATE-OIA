"""Four-epoch paired, from-initialization, source-isolated RGB screening trial."""
import argparse
import copy
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
import ci29_parent as parent
from ci29_parent import SEED,check,read,sha
import ci30_audit as audit
import ci30_predicate as decoder
import ci33_dual as model

STEPS=389
TOTAL=STEPS*4


@torch.no_grad()
def encode(p,rgb):
    return torch.cat([p.mod.driver.encode(p.backbone,v,p.mod.source) for v in (rgb,rgb.flip(-1))])


def optimize(p,nets,opt,raw,y,group,t,probe=False):
    progress=t/TOTAL
    lr=model.DESIGN['lr']*min(1.,progress/.08)*(.55+.45*math.cos(math.pi*max(0.,progress-.08)/.92))
    opt.param_groups[0]['lr']=lr;opt.zero_grad(set_to_none=True)
    y=torch.cat((y,y[:,model.FLIP]));group=group.repeat(2)
    active=t>STEPS
    rows=[]; diag={}
    for k,h in nets.items():
        loss,info=model.objective(p.mod,h,raw,y,group,k,active,probe)
        loss.backward()
        f=h['field'];r=[*f.r.parameters(),f.bias];skip={id(a) for a in r}
        blocks=[[a for a in f.parameters() if id(a) not in skip],r]
        if active:
            blocks.extend([list(h['local'].a.parameters()),list(h['local'].r.parameters())])
            blocks.extend([list(h[j].parameters()) for j in ('atom','reliability') if j in h])
        if probe:
            queries={'a':h['local'].a.query.weight,'r':h['local'].r.query.weight}
            if 'atom' in h:queries['atom_gain']=h['atom'].gain
            for q,w in queries.items():
                check(w.grad is not None and w.grad.norm()>0,'No gradient: '+k+q)
                info[q]=float(w.grad.norm())
            diag[k]=info
        norms=[nn.utils.clip_grad_norm_(b,1.,error_if_nonfinite=True) for b in blocks]
        rows.append(torch.stack([loss.detach(),torch.stack(norms).max()]))
    opt.step()
    check(not any(a.grad is not None for a in p.backbone.parameters()),'Trunk gradient')
    return lr,torch.stack(rows),diag


def smoke(root,p,nets,raw,y,grp):
    from fate_oia.engine.ci26_base import atomic,log,digest_state
    source=digest_state(nets.state_dict());tmp=copy.deepcopy(nets)
    opt=torch.optim.AdamW(tmp.parameters(),lr=.00075,weight_decay=.03)
    take=min(5,len(y)); q=torch.cat([r[:take] for r in raw.chunk(2)])
    _,_,diag=optimize(p,tmp,opt,q,y[:take],grp[:take],STEPS+1,True)
    optimize(p,tmp,opt,q,y[:take],grp[:take],STEPS+2)
    atom=tmp['atom']['atom']
    for k,v in atom.named_parameters():
        check(v.grad is not None and v.grad.norm()>0,'Atom failed to open: '+k)
        diag['atom']['step2_'+k]=float(v.grad.norm())
    check(digest_state(nets.state_dict())==source,'Probe contaminated initialization')
    atomic(root/'preflight.json',diag)
    log(root,'preflight',probe_n=take,actual_training_updates=0,checks=list(diag),atom=diag['atom'])


def train(root,p,nets,meta,resume):
    from fate_oia.engine.ci26_base import OrderedImages,atomic,digest_state,load,log,truth,object_sha256
    from fate_oia.engine.train_ci26 import check_batch_names,shuffled,verify_space
    opt=torch.optim.AdamW(nets.parameters(),lr=.00075,weight_decay=.03)
    loader=OrderedImages(p.ds,p.cfg,30,4,SEED)
    group_ids=np.unique(p.groups,return_inverse=True)[1].reshape(-1)
    path=root/'last.pth'; start=0
    if resume and path.exists():
        ck=load(path);start=ck['step']
        check(ck['identity']==meta['identity'] and 0<start<=TOTAL and sha(root/'preflight.json')==ck['probe'],'Bad resume')
        nets.load_state_dict(ck['nets']);opt.load_state_dict(ck['opt']);del ck
        log(root,'resume',step=start)
    for e in range(start//STEPS,4):
        order=shuffled(p.fit,SEED+e+1); names=[p.ds.samples[i].file_name for i in order]
        check(len(set(order))==len(order)==11646 and not set(names)&set(p.names),'Fit overlap')
        offset=max(0,start-e*STEPS);pos=offset*30;nets.train()
        for j,b in enumerate(loader.order(order[pos:]),offset):
            n=check_batch_names([b],names,pos);t=e*STEPS+j+1
            y=truth(b).cuda();grp=torch.as_tensor(group_ids[order[pos:pos+n]],device='cuda')
            raw=encode(p,b['image'].cuda(non_blocking=True))
            if t==1:smoke(root,p,nets,raw,y,grp)
            lr,out,diag=optimize(p,nets,opt,raw,y,grp,t,t==STEPS+1)
            if diag:atomic(root/'gradients.json',diag)
            if t==STEPS+2:
                check(nets['atom']['atom'].probe.weight.grad.norm()>0,'No atom training')
            pos+=n;del raw
            if t in (1,STEPS+1) or t%50==0 or pos==len(order):
                log(root,'update',epoch=e+1,n=pos,step=t,objective=out[:,0].tolist(),lr=lr,
                    max_norm=float(out[:,1].max()),peak_mib=torch.cuda.max_memory_reserved()//2**20)
            if t%100==0 or pos==len(order):
                verify_space(root,p.opt)
                atomic(path,dict(identity=meta['identity'],step=t,nets=nets.state_dict(),opt=opt.state_dict(),
                                 probe=sha(root/'preflight.json')))
        check(pos==len(order),'Partial epoch')
        log(root,'coverage',epoch=e+1,n=pos,step=t,order=object_sha256(order))
    ck=load(path);check(ck['step']==TOTAL and digest_state(ck['nets'])==digest_state(nets.state_dict()),'Checkpoint')
    nets.load_state_dict(ck['nets'])


@torch.no_grad()
def evaluate(root,p,nets):
    from fate_oia.engine.ci26_base import OrderedImages,log,truth
    from fate_oia.engine.train_ci26 import check_batch_names
    from fate_oia.engine.ci27_replay import atomic_npz
    loader=OrderedImages(p.eval_ds,p.cfg,30,3,SEED+1);nets.eval();pos=0;rows={}
    for b in loader.order(p.outer):
        n=check_batch_names([b],p.names,pos)
        check(np.array_equal(p.y[pos:pos+n],truth(b).numpy()),'Label order')
        raw=encode(p,b['image'].cuda(non_blocking=True))
        for k,h in nets.items():
            field,x,g,v,other,match,local,z=model.forward(p.mod,h,raw,k)
            values={k:z,k+'_off':model.joint(h,local['z'],match,'off'),k+'_opposite':model.joint(h,local['z'],match,'opposite'),
                    k+'_flat':model.joint(h,local['z'],match,'flat')}
            if k in ('cross','roll','atom'):
                for tag,addr in [('swap',other),('wrong',model.shift(other)),('static',p.mod.reader.propose(
                        h['local'],raw,h['field'].prior.logit().expand_as(field['z']))[0])]:
                    q=model.update(p.mod,h['local'],x,addr,v)['z']
                    values[k+'_'+tag]=model.joint(h,q,match)
            if k=='atom': values[k+'_no_atom']=model.forward(p.mod,h,raw,k,'no_atom')[-1]
            for key,q in values.items():rows.setdefault(key,[]).append(q[:n].cpu().numpy())
        pos+=n;del raw
        if pos==n or pos%900==0 or pos==len(p.outer):log(root,'eval',n=pos)
    check(pos==len(p.outer)==3124,'Incomplete eval')
    y=p.y.astype(bool);table={};out={k:np.concatenate(v) for k,v in rows.items()}
    for k,q in out.items():
        check(q.shape==(pos,25) and np.isfinite(q).all(),'Bad logits')
        prob=decoder.sigmoid(q);table[k]=audit.evaluate(y,prob>=p.tau,prob,decoder.sigmoid(out['dual'])>=p.tau)
    for k in model.ARMS:log(root,'score',arm=k,scores=table[k]['f1'],equal_tp=table[k]['equal_tp'])
    digest=atomic_npz(root/'pred.npz',names=np.asarray(p.names),y=y,tau=p.tau,**out)
    return table,digest


def run(root,resume):
    from fate_oia.engine.ci26_base import atomic,log,digest_state,object_sha256
    from fate_oia.engine.train_ci26 import verify_space
    root.mkdir(exist_ok=resume);check(not (root/'COMPLETE.json').exists(),'Already complete')
    p=parent.prepare('pilot');nets=model.fresh(p,model.ARMS)
    check(len({digest_state(h['field'].state_dict()) for h in nets.values()})==1 and
          len({digest_state(h['local'].state_dict()) for h in nets.values()})==1,'Unpaired initialization')
    check(not set(np.asarray(p.groups)[p.fit])&set(np.asarray(p.groups)[p.outer]),'Source overlap')
    meta=dict(design=model.DESIGN,arms=list(model.ARMS),primary='atom',epochs=4,batch=30,fit=len(p.fit),outer=len(p.outer),
              seed=SEED,source={f.name:sha(f) for f in sorted(Path(__file__).parent.glob('*.py'))},frozen=p.public,
              uses_test=False,feature_cache=False,task_init='fresh',initial=digest_state(nets.state_dict()),
              split=[object_sha256(s) for s in (p.fit,p.cal,p.outer)],tau=p.tau.tolist(),
              params={k:sum(v.numel() for v in h.parameters() if v.requires_grad) for k,h in nets.items()})
    meta['identity']=object_sha256(meta)
    if resume:check(read(root/'manifest.json')==meta,'Changed source, split or initialization')
    else:atomic(root/'manifest.json',meta)
    log(root,'init',identity=meta['identity'],params=meta['params'],free_mib=verify_space(root,p.opt))
    train(root,p,nets,meta,resume)
    table,digest=evaluate(root,p,nets)
    check(digest_state(p.backbone.state_dict())==p.public,'Frozen weights changed')
    files={k:sha(root/k) for k in ('preflight.json','gradients.json')}
    files['pred.npz']=digest
    atomic(root/'COMPLETE.json',dict(identity=meta['identity'],exact=True,steps=TOTAL,n=len(p.outer),scores=table,
           checkpoint=sha(root/'last.pth'),trained={k:digest_state(h.state_dict()) for k,h in nets.items()},files=files))
    log(root,'complete',primary=table['atom']['f1'],digest=digest)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',required=True,type=Path);ap.add_argument('--resume',action='store_true')
    run(**vars(ap.parse_args()))
