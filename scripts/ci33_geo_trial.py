"""One from-scratch paired parent, isolated residual experiments, no ensemble."""
import argparse
import copy
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import ci33_geo as geo
import ci33_risk_trial as tr
from ci33_mjs_trial import diag, STEPS, TOTAL, PARENT, encode, exact_path, dec, audit
from ci29_parent import SEED, prepare, check, read, sha
from fate_oia.engine.ci26_base import OrderedImages, atomic, log, load, digest_state, object_sha256, truth
from fate_oia.engine.train_ci26 import check_batch_names, shuffled, verify_space

REF='5bb7699c3cb2ed2e356f0042cfe686d2866c7a386b9cdb26e40849254e3289d5'


@torch.no_grad()
def inputs(p,h,raw,probe=False):
    s=diag.extract(p.mod,h,raw,False)
    loc,aux,_,dep=diag.read(p.mod,h,s,s['live'])
    alt,ctl,_,static=diag.read(p.mod,h,s,s['static'])
    # Same terminal predicate message for all three action estimates, as in the archived risk audit.
    field=diag.dual.joint(h,torch.cat((s['field']['z'][:,:4],loc['z'][:,4:]),1),None)
    live=dep[:,2:4];cut=torch.as_tensor(dec.logit(p.tau)[2:4],device=raw.device,dtype=live.dtype)
    safe=geo.penalty(live,static[:,2:4],field[:,2:4],cut)
    def support(a):
        if probe:
            check((a.gt(0).sum(-1)==96).all() and (a.sum(-1)-1).abs().max()<2.e-6,'Read budget')
        return geo.select(raw,h['field'].geo,a)
    if probe:
        f=h['field'];w=(f.signs*F.softplus(f.factor)).cpu().numpy()
        native,mirror=loc['z'].chunk(2)
        z=dec.signed_readout(native.cpu().numpy(),mirror.cpu().numpy(),w,f.prior.cpu().numpy())
        np.testing.assert_allclose(z[:,:4],dep[:len(native),:4].cpu().numpy(),rtol=0,atol=1.e-5)
    return support(aux['aa']),support(ctl['aa']),live,safe


def step(p,model,opts,b,g,t,probe):
    h=model['parent'];arms=model['arms'];y=truth(b).cuda()
    y=torch.cat((y,y[:,diag.dual.FLIP]));group=torch.as_tensor(g,device='cuda').repeat(2)
    raw=encode(p,b['image'].cuda(non_blocking=True));r=t/TOTAL
    lr=.00075*min(1.,r/.08)*(.55+.45*math.cos(math.pi*max(0.,r-.08)/.92))
    for opt in opts:
        opt.zero_grad(set_to_none=True);opt.param_groups[0]['lr']=lr
    val,_,_=diag.old.objective(p,h,raw,y,group,'paired',t>STEPS,False)
    val.backward();loss=[val.detach()];stats={}
    f=h['field'];rp=[*f.r.parameters(),f.bias];skip={id(v) for v in rp}
    blocks=[[v for v in f.parameters() if id(v) not in skip],rp]
    if t>STEPS:
        blocks.append(list(h['detail'].parameters()))
        dynamic,static,live,safe=inputs(p,h,raw,probe)
        if probe:before=[q.grad.clone() if q.grad is not None else None for q in h.parameters()]
        for k,m in arms.items():
            delta=m(static if k=='static' else dynamic,k,t)
            aux=geo.objective(delta,live,y[:,2:4],safe,k);aux.backward()
            loss.append(aux.detach());blocks.append(list(m.parameters()))
            if probe:
                stats[k]=dict(delta=float(delta.detach().abs().mean()),out=float(m.out.weight.grad.norm()),
                              scale=float(m.scale.weight.grad.norm()),projection=float(m.proj[0].weight.grad.norm()))
        if probe:
            check(all((u is None and q.grad is None) or (u is not None and torch.equal(u,q.grad))
                      for u,q in zip(before,h.parameters())),'Parent gradient changed')
            check(stats['geo']['out']>0 and (stats['geo']['delta']==0 if t==390 else
                  min(stats['geo'][k] for k in ('scale','projection','delta'))>0),'Dead or nonzero-initialized residual')
            check(stats['no_geo']['scale']==0,'Invalid placebo')
    for block in blocks:nn.utils.clip_grad_norm_(block,1.,error_if_nonfinite=True)
    check(not any(v.grad is not None for v in p.backbone.parameters()),'Backbone gradient')
    for opt in opts:opt.step()
    return torch.stack(loss),stats,lr


def train(p,root,model,identity,smoke,resume):
    opts=[torch.optim.AdamW(model[k].parameters(),lr=.00075,weight_decay=wd)
          for k,wd in [('parent',.03),('arms',.05)]]
    gid=np.unique(p.groups,return_inverse=True)[1].reshape(-1);path=root/'last.pth';start=0
    if resume:
        ck=load(path);start=ck['step'];check(ck['identity']==identity and 0<start<=TOTAL,'Bad resume')
        model.load_state_dict(ck['model'])
        for opt,state in zip(opts,ck['opts']):opt.load_state_dict(state)
        del ck;log(root,'resume',step=start)
    loader=OrderedImages(p.ds,p.cfg,30,0 if smoke else 4,SEED)
    if smoke:
        ids=shuffled(p.fit,SEED+2)[:30];batch=next(iter(loader.order(ids)))
        for t in (1,390,391):
            loss,stats,_=step(p,model,opts,batch,gid[ids],t,True)
            check(torch.isfinite(loss).all(),'Bad loss')
        exact_path(p,model['parent'],encode(p,batch['image'].cuda()))
        print('TRAIN_OK',identity,stats['geo'],torch.cuda.max_memory_reserved()//2**20,flush=True);return
    for e in range(start//STEPS,4):
        ids=shuffled(p.fit,SEED+e+1);names=[p.ds.samples[i].file_name for i in ids]
        check(len(set(ids))==len(ids)==11646 and not set(names)&set(p.names),'Fit overlap')
        offset=max(0,start-e*STEPS);pos=offset*30;model.train()
        for j,b in enumerate(loader.order(ids[pos:]),offset):
            n=check_batch_names([b],names,pos);t=e*STEPS+j+1
            val,stats,lr=step(p,model,opts,b,gid[ids[pos:pos+n]],t,t in (390,391,584,1200))
            if stats:log(root,'probe',step=t,stats=stats)
            pos+=n
            if j==0 or t%100==0 or pos==len(ids):
                values=val.tolist();check(np.isfinite(values).all(),'Nonfinite loss')
                log(root,'update',step=t,epoch=e+1,n=pos,objective=values,lr=lr,peak_mib=torch.cuda.max_memory_reserved()//2**20)
            if t%100==0 or pos==len(ids):
                verify_space(root,p.opt)
                atomic(path,dict(identity=identity,step=t,model=model.state_dict(),opts=[o.state_dict() for o in opts]))
        check(pos==len(ids),'Partial epoch')
        log(root,'coverage',step=t,epoch=e+1,n=pos,order=object_sha256(ids))
    ck=load(path);check(ck['step']==TOTAL and digest_state(ck['model'])==digest_state(model.state_dict()),'Bad checkpoint')
    model.load_state_dict(ck['model'])


@torch.no_grad()
def evaluate(p,model,root,src,m):
    from fate_oia.engine.ci27_replay import atomic_npz
    model.eval();h=model['parent'];f=h['field'];out={};scores={}
    edges=(f.signs*F.softplus(f.factor)).cpu().numpy()
    spec=dict(prior=m['prior'],groups=m['groups'],mirror=.25,reflect=dec.PI.tolist(),tau=m['tau'],edges=edges)
    pars=[torch.as_tensor(np.asarray(m['pars'][k])[13:,1::2],device='cuda') for k in ('mean','coef')]
    loader=OrderedImages(p.ds,p.cfg,30,3,SEED+1)
    with np.load(src/'pred.npz',allow_pickle=False) as archive:
        np.testing.assert_array_equal(edges,archive['original_edges'])
        for part,ids in [('outer',p.outer),('cal',p.cal)]:
            names=[p.ds.samples[i].file_name for i in ids]
            labels=np.asarray([p.ds.samples[i].action+p.ds.samples[i].reason for i in ids],bool)
            np.testing.assert_array_equal(archive[part+'_names'],names);np.testing.assert_array_equal(archive[part+'_y'],labels)
            original={k:archive[part+'_original_'+k] for k in ('views','delta')}
            pos=0;rows={};scores[part]={};actual={k:[] for k in original}
            for batch in loader.order(ids):
                n=check_batch_names([batch],names,pos);np.testing.assert_array_equal(truth(batch).numpy(),labels[pos:pos+n])
                raw=encode(p,batch['image'].cuda(non_blocking=True))
                if pos==0:exact_path(p,h,raw)
                obs=tr.observe(p,h,raw,pars,False)
                for k in original:
                    np.testing.assert_array_equal(obs[k],original[k][pos:pos+n]);actual[k].append(obs[k])
                a,s,_,_=inputs(p,h,raw,True)
                def save(key,value):
                    rows.setdefault(key,[]).append(torch.stack(value.chunk(2),1).cpu().numpy())
                for k,r in model['arms'].items():save(k,r(s if k=='static' else a,k,50000+pos))
                r=model['arms']['geo']
                save('replace_static',r(s));save('replace_shuffled',r(a,'shuffled_geo',50000+pos))
                save('replace_mean',r(a,'mean_only'));save('replace_no_geo',r(a,'no_geo'))
                pos+=n
                if pos==n or pos%900==0 or pos==len(ids):log(root,part,n=pos)
            check(pos==len(ids),'Partial evaluation')
            z=tr.replay(np.concatenate(actual['views']),np.concatenate(actual['delta']),spec)
            for k,values in rows.items():
                d=out[part+'_'+k]=np.concatenate(values)
                new=z.copy();new[:,2:4]+=.75*d[:,0].astype(float)+.25*d[:,1,::-1].astype(float)
                prob=dec.sigmoid(new);bits=prob>=p.tau
                scores[part][k]=audit.evaluate(labels,bits,prob,bits)['f1']
            out[part+'_names']=np.asarray(names);out[part+'_y']=labels
            log(root,'measured',part=part,scores=scores[part])
    return scores,atomic_npz(root/'pred.npz',**out)


def run(root,smoke,resume):
    src=root.parent/'ci29_ci33risk01';base=read(src/'manifest.json')
    check(sha(src/'pred.npz')==REF and read(src/'COMPLETE.json')['trained']['original']==PARENT,'Reference missing')
    p=prepare('pilot');head=diag.old.fresh(p)['paired']
    check(digest_state(head.state_dict())==base['initial']['original'] and p.public==base['public'] and
          p.tau.tolist()==base['tau'] and [object_sha256(q) for q in (p.fit,p.cal,p.outer)]==base['split'] and
          p.mod.driver.DESIGN['depth']==geo.PLAN['layers'],'Parent or split changed')
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(330512)
        initial=geo.LateralRead().cuda()
    arms=nn.ModuleDict({k:copy.deepcopy(initial) for k in geo.ARMS})
    model=nn.ModuleDict(dict(parent=head,arms=arms))
    meta=dict(plan=geo.PLAN,seed=SEED,reference=REF,initial=digest_state(initial.state_dict()),
              params=sum(q.numel() for q in initial.parameters()),arms=list(geo.ARMS),
              source={f.name:sha(f) for f in sorted(Path(__file__).parent.glob('*.py'))},
              task_init='fresh',uses_test=False,feature_cache=False,
              **{k:base[k] for k in ('split','public','tau','prior','groups','pars')})
    identity=meta['identity']=object_sha256(meta)
    if not smoke:
        if resume:check(read(root/'manifest.json')==meta,'Protocol changed')
        else:atomic(root/'manifest.json',meta)
        log(root,'init',identity=identity,free_mib=verify_space(root,p.opt))
    train(p,root,model,identity,smoke,resume)
    if smoke:return
    check(digest_state(head.state_dict())==PARENT,'Parent parameter drift')
    hashes={k:digest_state(a.state_dict()) for k,a in arms.items()}
    check(len(set(hashes.values()))==len(arms),'Duplicate arms')
    log(root,'reference',parent=PARENT)
    scores,digest=evaluate(p,model,root,src,meta)
    check(digest_state(head.state_dict())==PARENT and digest_state(p.backbone.state_dict())==p.public and
          hashes=={k:digest_state(a.state_dict()) for k,a in arms.items()},'Evaluation drift')
    atomic(root/'COMPLETE.json',dict(identity=identity,n=3124,cal=1312,steps=TOTAL,exact=True,parent=PARENT,
           trained=hashes,scores=scores,checkpoint=sha(root/'last.pth'),files={'pred.npz':digest}))
    log(root,'complete',scores=scores,digest=digest)


if __name__=='__main__':
    import msvcrt
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--resume',action='store_true');parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    if args.smoke:run(**vars(args))
    else:
        args.root.mkdir(exist_ok=args.resume);check(not (args.root/'COMPLETE.json').exists(),'Already completed')
        with (args.root/'lock').open('a+b') as lock:
            lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            try:run(**vars(args))
            except Exception as exc:log(args.root,'failed',message=str(exc)[:430]);raise
            finally:lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)
