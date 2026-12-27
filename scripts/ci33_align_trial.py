"""Single-image matched supervision trial: never average predictions or use test inputs."""
import argparse
import copy
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from ci29_parent import check, read, sha, SEED, prepare
from ci33_trial import encode, STEPS, TOTAL
from ci33_moments import grammar
import ci33_align as recipe
import ci33_increment as diag
import ci33_axis as axis
import ci30_audit as audit
import ci30_predicate as dec


def step(p,nets,opt,batch,groups,t,probe):
    from fate_oia.engine.ci26_base import truth
    y=truth(batch).cuda();y=torch.cat((y,y[:,diag.dual.FLIP]))
    raw=encode(p,batch['image'].cuda(non_blocking=True))
    g=torch.as_tensor(groups,device='cuda').repeat(2)
    ratio=t/TOTAL;lr=.00075*min(1.,ratio/.08)*(.55+.45*math.cos(math.pi*max(0.,ratio-.08)/.92))
    opt.param_groups[0]['lr']=lr;opt.zero_grad(set_to_none=True)
    losses=[];info={};stats={};grad={}
    for arm,h in nets.items():
        f=h['field']
        if t<=STEPS:
            loss=diag.dual.task(p.mod,f(raw),y,f.prior)
        else:
            loss,report,stats[arm]=recipe.objective(p,h,raw,y,g,arm,t,probe)
            if report:info[arm]=report
        loss.backward();r=[*f.r.parameters(),f.bias];exclude={id(v) for v in r}
        blocks=[[v for v in f.parameters() if id(v) not in exclude],r]
        if t>STEPS:
            blocks.append(list(h['detail'].parameters()))
            if probe:grad[arm]=torch.cat([v.grad.detach().flatten() for v in h['detail'].cond.parameters()])
        for block in blocks:nn.utils.clip_grad_norm_(block,1.,error_if_nonfinite=True)
        losses.append(loss.detach())
    if grad:
        for k in grad:
            info[k]['gradient_distance']={j:float((grad[k]-v).norm()/v.norm().clamp_min(1.e-8)) for j,v in grad.items()}
        check(info['write']['gradient_distance']['original']>0,'Missing deployed action effect')
    opt.step()
    return torch.stack(losses),info,stats,lr


def train(p,nets,root,identity,resume,smoke):
    from fate_oia.engine.ci26_base import OrderedImages,log,load,atomic,digest_state,object_sha256
    from fate_oia.engine.train_ci26 import verify_space,shuffled,check_batch_names
    opt=torch.optim.AdamW(nets.parameters(),lr=.00075,weight_decay=.03)
    path=root/'last.pth';start=0;totals={}
    if resume and path.exists():
        ck=load(path);start=ck['step'];check(ck['identity']==identity and 0<start<=TOTAL,'Resume')
        nets.load_state_dict(ck['nets']);opt.load_state_dict(ck['opt']);totals={k:v.cuda() for k,v in ck['totals'].items()};del ck
        log(root,'resume',step=start)
    gid=np.unique(p.groups,return_inverse=True)[1].reshape(-1)
    loader=OrderedImages(p.ds,p.cfg,30,1 if smoke else 4,SEED)
    if smoke:
        b=next(iter(loader.order(p.fit[:30])))
        z,info,_,_=step(p,nets,opt,b,gid[p.fit[:30]],STEPS+1,True)
        check(torch.isfinite(z).all() and set(info)==set(nets),'Invalid smoke')
        print('TRAIN_OK',identity,info,torch.cuda.max_memory_reserved()//2**20,flush=True);return
    for e in range(start//STEPS,4):
        order=shuffled(p.fit,SEED+e+1);names=[p.ds.samples[i].file_name for i in order]
        check(len(set(order))==len(order)==11646 and not set(names)&set(p.names),'Overlap')
        offset=max(0,start-e*STEPS);pos=offset*30;nets.train()
        for j,b in enumerate(loader.order(order[pos:]),offset):
            n=check_batch_names([b],names,pos);t=e*STEPS+j+1
            val,info,stats,lr=step(p,nets,opt,b,gid[order[pos:pos+n]],t,t in (STEPS+1,STEPS+195))
            for k,v in stats.items():
                if k not in totals:totals[k]=torch.zeros_like(v,dtype=torch.float64)
                totals[k]+=v.detach()
            if info:atomic(root/('gradients.json' if t==STEPS+1 else 'alignment.json'),info)
            pos+=n
            if j==0 or t%100==0 or pos==len(order):
                values=val.tolist();check(np.isfinite(values).all() and (e or len(set(values))==1),'Warmup or objective')
                log(root,'update',epoch=e+1,step=t,n=pos,objective=values,lr=lr,peak_mib=torch.cuda.max_memory_reserved()//2**20)
            if t%100==0 or pos==len(order):
                verify_space(root,p.opt)
                atomic(path,dict(identity=identity,step=t,nets=nets.state_dict(),opt=opt.state_dict(),totals=totals))
        check(pos==len(order),'Coverage')
        log(root,'coverage',epoch=e+1,n=pos,step=t,order=object_sha256(order),totals={k:v.tolist() for k,v in totals.items()})
    ck=load(path);check(ck['step']==TOTAL and digest_state(ck['nets'])==digest_state(nets.state_dict()),'Checkpoint')
    nets.load_state_dict(ck['nets'])
    check(set(totals)==set(nets) and all(torch.isfinite(t).all() for t in totals.values()),'Missing diagnostics')


@torch.no_grad()
def evaluate(root,p,nets,m):
    from fate_oia.engine.ci26_base import OrderedImages,log,truth
    from fate_oia.engine.ci27_replay import atomic_npz
    from fate_oia.engine.train_ci26 import check_batch_names
    loader=OrderedImages(p.eval_ds,p.cfg,30,3,SEED+1);nets.eval();pos=0;record={}
    gid=np.unique(p.groups,return_inverse=True)[1].reshape(-1)
    def add(k,v):record.setdefault(k,[]).append(torch.stack(v.chunk(2),1).cpu().numpy())
    for b in loader.order(p.outer):
        n=check_batch_names([b],p.names,pos)
        check(np.array_equal(truth(b).numpy(),p.y[pos:pos+n]),'Label drift')
        raw=encode(p,b['image'].cuda(non_blocking=True));group=torch.as_tensor(gid[p.outer[pos:pos+n]],device='cuda')
        for arm,h in nets.items():
            s=diag.extract(p.mod,h,raw,False);live,aux,_,_=recipe.read(p.mod,h,s,s['live'],arm);add(arm+'_views',live['z'])
            q,_,valid,ix=diag.cross_query(h['detail'],s,group,SEED+pos,False)
            check(valid.all() and (group[ix[:n]]!=group[:,None]).all() and torch.equal(ix[n:],ix[:n,diag.PI]+n),'Donor')
            check((aux['aa'].gt(0).sum(-1)==96).all() and (s['ar'].gt(0).sum(-1)==48).all(),'Budget')
            if arm=='original':
                donor=ix;record.setdefault('donor',[]).append(ix[:n].cpu().numpy()+pos)
                record.setdefault('donor_flip',[]).append(ix[n:].cpu().numpy()-n+pos)
            else:check(torch.equal(ix,donor),'Inconsistent donors')
            for mode,query in [('static',s['static']),('same',q),('swap',s['swap'])]:
                alt,baux,_,_=recipe.read(p.mod,h,s,query,arm);key=arm+'_'+mode
                check(torch.equal(live['z'][:,4:],alt['z'][:,4:]),'Reason changed before message')
                add(key,alt['z'][:,:4]);add(key+'_common',((aux['aa']>0)&(baux['aa']>0)).sum(-1).byte())
            if arm in ('shared','sham','strata'):
                for mode in ('drop_visual','drop_condition'):
                    add(arm+'_'+mode,recipe.read(p.mod,h,s,s['live'],arm,mode)[0]['z'][:,:4])
                # Same-image output under a third-image condition for both query and interaction.
                c=s['c'].gather(0,ix[...,None].expand_as(s['c']))
                add(arm+'_visual',aux['vis']);add(arm+'_alternate',recipe.visual(h['detail'],s,c,q)[0])
        pos+=n;del raw
        if pos==n or pos%900==0 or pos==len(p.outer):log(root,'eval',n=pos)
    check(pos==len(p.names)==3124,'Missing evaluation rows')
    out={k:np.concatenate(v) for k,v in record.items()};y=p.y.astype(bool);scores={}
    with np.load('../ci29_ci33fine01/pred.npz',allow_pickle=False) as prev:
        for i,k in enumerate(['paired_native','paired_flip']):np.testing.assert_array_equal(out['original_views'][:,i],prev[k])
    for arm,h in nets.items():
        f=h['field'];v=out[arm+'_views'];w=(f.signs*nn.functional.softplus(f.factor)).cpu().numpy();out[arm+'_edges']=w
        spec=dict(prior=m['prior'],groups=m['groups'],tau=m['tau'],mirror=.25,reflect=dec.PI.tolist(),edges=w.tolist())
        for mode in ('live','static','same','swap','no_kl','no_write'):
            views=v.copy()
            if mode in ('static','same','swap'):views[:,:,:4]=out[arm+'_'+mode]
            z=axis.read(views[:,0],views[:,1],spec,'off' if mode=='no_kl' else 'joint')
            if mode=='no_write':z[:,:4]=dec.combine(views[:,0].astype(float),views[:,1].astype(float))
            prob=dec.sigmoid(z);bits=prob>=p.tau
            scores[arm+'_'+mode]=audit.evaluate(y,bits,prob,bits)['f1']
    digest=atomic_npz(root/'pred.npz',names=np.asarray(p.names),y=y,tau=p.tau,**out)
    return scores,digest


def run(root,smoke,resume):
    from fate_oia.engine.ci26_base import log,atomic,digest_state,object_sha256
    from fate_oia.engine.train_ci26 import verify_space
    p=prepare('pilot');ref=diag.old.fresh(p)['paired'];nets=nn.ModuleDict({k:copy.deepcopy(ref) for k in recipe.ARMS})
    check(not set(np.array(p.groups)[p.fit])&set(np.array(p.groups)[p.outer]),'Source overlap')
    labels=np.asarray([p.ds.samples[i].action+p.ds.samples[i].reason for i in p.fit],bool)
    check(len(set(digest_state(v.state_dict()) for v in nets.values()))==1,'Unpaired base')
    for k in recipe.ARMS[2:]:recipe.attach(nets[k])
    initial={k:digest_state(v.state_dict()) for k,v in nets.items()}
    check(len(set(list(initial.values())[2:]))==1,'Unpaired split')
    m=dict(plan=recipe.PLAN,primary=recipe.PLAN['primary'],seed=SEED,arms=list(nets),initial=initial,
           source={f.name:sha(f) for f in sorted(Path(__file__).parent.glob('*.py'))},public=p.public,
           split=[object_sha256(s) for s in (p.fit,p.cal,p.outer)],fit=len(p.fit),outer=len(p.outer),uses_test=False,
           feature_cache=False,task_init='fresh',tau=p.tau.tolist(),prior=ref['field'].prior.tolist(),groups=grammar(labels)[:2])
    m['identity']=object_sha256(m)
    if smoke:return train(p,nets,root,m['identity'],False,True)
    if resume:check(read(root/'manifest.json')==m,'Resume mismatch')
    else:atomic(root/'manifest.json',m)
    log(root,'init',identity=m['identity'],free_mib=verify_space(root,p.opt))
    train(p,nets,root,m['identity'],resume,False);trained={k:digest_state(v.state_dict()) for k,v in nets.items()}
    check(trained['original']=='0a748ed2db922ad9297da052df107c3c5a873419a5cec670417d3435ecf380b3','Original training drift')
    scores,digest=evaluate(root,p,nets,m)
    check(all(trained[k]==digest_state(v.state_dict()) for k,v in nets.items()) and digest_state(p.backbone.state_dict())==p.public,'Drift')
    atomic(root/'COMPLETE.json',dict(identity=m['identity'],n=3124,steps=TOTAL,exact=True,scores=scores,trained=trained,
           checkpoint=sha(root/'last.pth'),files={'pred.npz':digest,'gradients.json':sha(root/'gradients.json'),
                                               'alignment.json':sha(root/'alignment.json')}))
    log(root,'complete',scores=scores,digest=digest)


if __name__=='__main__':
    import msvcrt
    from fate_oia.engine.ci26_base import log
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--resume',action='store_true');ap.add_argument('--smoke',action='store_true');args=ap.parse_args()
    if args.smoke:run(**vars(args))
    else:
        args.root.mkdir(exist_ok=args.resume);check(not (args.root/'COMPLETE.json').exists(),'Completed')
        with (args.root/'lock').open('a+b') as lock:
            lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            try:run(**vars(args))
            except Exception as exc:log(args.root,'failed',message=str(exc)[:420]);raise
            finally:lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)
