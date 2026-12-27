"""One common RGB warm-up, fit-only gradient sketches, then paired FFN interventions."""
import argparse
import copy
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
import ci33_psf as study
import ci33_increment as diag
from ci33_mjs_trial import PARENT,exact_path
from ci33_moments import grammar
from ci33_trial import encode,STEPS,TOTAL
from ci29_parent import SEED,prepare,read,sha,check
import ci30_predicate as dec
import ci30_audit as audit
import ci33_axis as axis


def batch(b,groups):
    from fate_oia.engine.ci26_base import truth
    im=b['image'].cuda(non_blocking=True);y=truth(b).cuda()
    return im,torch.cat((y,y[:,study.dual.FLIP])),torch.as_tensor(groups,device='cuda').repeat(2)


def visual(p,contexts,update=None,merged=None):
    with torch.no_grad():
        return torch.cat([study.trunk(p,c,update,merged) for c in contexts])


def pullback(p,contexts,delta,raw,seeds,verify=False):
    # The head objective spans both views and the full batch. Only its VJPs may be split.
    out=[torch.zeros_like(delta) for _ in seeds];n=len(raw)//2
    for i,c in enumerate(contexts):
        v=study.trunk(p,c,delta,recompute=False);sl=slice(i*n,(i+1)*n)
        if verify:check(torch.equal(v.detach(),raw[sl]),'Forward recomputation changed')
        for j,d in enumerate(seeds):
            out[j].add_(torch.autograd.grad(v,delta,d[sl],retain_graph=j+1<len(seeds))[0])
        del v
    return out


def sketch(p,head,gid,loader,root,smoke):
    from fate_oia.engine.ci26_base import log,object_sha256,digest_state
    from fate_oia.engine.train_ci26 import shuffled,check_batch_names
    k=2 if smoke else study.PLAN['sketch_batches'];indices=shuffled(p.fit,study.PLAN['sketch_seed'])[:30*k]
    check(set(indices)<=set(p.fit) and len(set(indices))==k*30,'Sketch leakage')
    names=[p.ds.samples[i].file_name for i in indices];pos=0
    mean=torch.zeros((2,2,3,5,384,1536),device='cuda');sq=torch.zeros_like(mean)
    frozen=digest_state(head.state_dict());head.eval()
    for j,b in enumerate(loader.order(indices)):
        n=check_batch_names([b],names,pos);check(n==30,'Sketch batch')
        im,y,g=batch(b,gid[indices[pos:pos+n]]);pos+=n
        ctx=[study.prefix(p,v) for v in (im,im.flip(-1))]
        x=visual(p,ctx).requires_grad_(True);target=study.measure(p,head,x,y,g)
        seeds=[torch.autograd.grad(t,x,retain_graph=i!=3)[0] for i,t in enumerate(target)]
        delta=mean.new_zeros(5,384,1536,requires_grad=True)
        act,rs,neg,sham=pullback(p,ctx,delta,x,seeds,j==0)
        u=torch.stack([torch.stack((rs-t,t,act)) for t in (neg,sham)])
        mean[j%2].add_(u);sq[j%2].addcmul_(u,u)
        if not smoke and (j==0 or (j+1)%8==0):log(root,'sketch',batch=j+1,n=pos,peak_mib=torch.cuda.max_memory_reserved()//2**20)
        del seeds,delta,x,target,u,ctx
    check(pos==30*k and frozen==digest_state(head.state_dict()),'Warm-up changed')
    head.train();a,info=study.basis(mean.sum(0)/k,sq.sum(0)/k)
    info.update(n=pos,order=object_sha256(indices),batches=k,warm=frozen)
    if not smoke:
        halves=[study.basis(m/(k//2),s/(k//2))[0] for m,s in zip(mean,sq)]
        def overlap(x,v):
            x=x.reshape(5,3,2,1536);v=v.reshape(5,3,2,1536)
            return ((x@v.transpose(-2,-1)).square().sum((-1,-2))*.5).tolist()
        info.update(half_overlap=overlap(halves[0][0],halves[1][0]),sham_overlap=overlap(a[0],a[1]),
                    random_overlap=overlap(a[0],a[2]))
    return a,info


def head_clip(h,active):
    f=h['field'];rp=[*f.r.parameters(),f.bias];skip={id(v) for v in rp}
    blocks=[[v for v in f.parameters() if id(v) not in skip],rp]
    if active:blocks.append(list(h['detail'].parameters()))
    for block in blocks:nn.utils.clip_grad_norm_(block,1.,error_if_nonfinite=True)


def adapt(p,head,adapter,optimizer,k,ctx,y,g,lr,probe,base=None):
    optimizer.zero_grad(set_to_none=True);optimizer.param_groups[0]['lr']=lr
    rate=study.PLAN['lr_b']*lr/.00075;optimizer.param_groups[1]['lr']=rate
    delta=adapter.delta().detach().requires_grad_(True);x=visual(p,ctx,delta).requires_grad_(True)
    if base is not None:check(torch.equal(base,x),'Nonzero warm-start update')
    total,r,counts,pair,recovered=study.losses(p,head,x,y,g)
    protected=k in ('role','sham');split=protected or probe
    if split:
        s,t=study.roles(r,k=='sham')
        seeds=[torch.autograd.grad(v,x,retain_graph=True)[0] for v in (s,t)]
    else:seeds=[]
    total.backward();seeds.append(x.grad-seeds[0]-seeds[1] if protected else x.grad);head_clip(head,True)
    grads=pullback(p,ctx,delta,x,seeds,probe);del seeds,x,delta
    grads=[v@adapter.A.transpose(1,2) for v in grads];b=adapter.B;mix=grads[-1]
    if split:
        gs,gr=grads[:2];ga=mix if protected else mix-gs-gr
        if protected:mix=study.route(gs,gr,ga)
    b.grad=mix+study.spectrum(b.detach());before=b.detach().clone()
    nn.utils.clip_grad_norm_([b],1.,error_if_nonfinite=True);optimizer.step();adapter.bound()
    step=before-b.detach();info={}
    if split:
        terms=torch.stack((gs,gr,ga));align=lambda a:((terms*a).sum((2,3))/(terms.norm(dim=(2,3))*a.norm(dim=(1,2))).clamp_min(1.e-25))
        pre=align(b.grad);post=align(step)
        # Count actual descent disagreements, including Adam history, decay and the column cap.
        summary=torch.stack((pre,post,(pre<0).float(),(post<0).float(),((pre>=0)&(post<0)).float()))
    else:summary=None
    if probe:
        torch.testing.assert_close(pair,recovered,atol=1.e-6,rtol=2.e-6)
        values=torch.linalg.svdvals(b.detach());norms=step.reshape(5,384,3,2).norm(dim=(1,3))
        check((norms>0).all() and torch.isfinite(values).all() and (values[:,0]>0).all(),'Inactive write')
        info=dict(pre=pre.tolist(),post=post.tolist(),update=norms.tolist(),singular=values.tolist(),
                  magnitude=terms.norm(dim=(2,3)).tolist(),lr=rate)
    return total.detach(),counts,info,summary


def branch(nets,opts,bases):
    from fate_oia.engine.ci26_base import digest_state
    base=nets['original'];initial=opts['original'].state_dict();adapters=nn.ModuleDict()
    for k,index in zip(study.ARMS[1:],(2,0,1,0)):
        nets[k]=copy.deepcopy(base);adapters[k]=study.Projection(bases[index].clone())
        opt=torch.optim.AdamW(nets[k].parameters(),lr=.00075,weight_decay=.03)
        opt.load_state_dict(copy.deepcopy(initial))
        check(digest_state(opt.state_dict())==digest_state(initial),'Adam warm history mismatch')
        opt.add_param_group(dict(params=[adapters[k].B],lr=study.PLAN['lr_b'],weight_decay=study.PLAN['wd_b']))
        opts[k]=opt
    check(len({digest_state(h.state_dict()) for h in nets.values()})==1,'Unequal fork')
    return adapters


def step(p,nets,opts,adapters,im,y,g,t,probe):
    r=t/TOTAL;lr=.00075*min(1.,r/.08)*(.55+.45*math.cos(math.pi*max(0.,r-.08)/.92))
    opt=opts['original'];opt.param_groups[0]['lr']=lr;opt.zero_grad(set_to_none=True)
    h=nets['original'];raw=encode(p,im);active=t>STEPS
    obj,_,pairs=study.old.objective(p,h,raw,y,g,'paired',active,False)
    obj.backward();head_clip(h,active);opt.step();loss=[obj.detach()];stats={};effects={}
    if adapters is not None:
        ctx=[study.prefix(p,v) for v in (im,im.flip(-1))]
        for k,a in adapters.items():
            val,c,rec,s=adapt(p,nets[k],a,opts[k],k,ctx,y,g,lr,probe,raw if t==779 else None)
            loss.append(val)
            if probe:
                check(torch.equal(c,pairs),'Pair membership mismatch');stats[k]=rec
            if k in ('role','sham'):effects[k]=s
        if t==779:check(all(torch.equal(z,loss[0]) for z in loss),'Unequal initial objectives')
    check(not any(v.grad is not None for v in p.backbone.parameters()),'Backbone drift')
    return torch.stack(loss),pairs,stats,effects,lr


def train(p,nets,root,identity,resume,smoke):
    from fate_oia.engine.ci26_base import OrderedImages,atomic,load,log,digest_state,object_sha256
    from fate_oia.engine.train_ci26 import shuffled,verify_space,check_batch_names
    loader=OrderedImages(p.ds,p.cfg,30,1 if smoke else 4,SEED)
    gid=np.unique(p.groups,return_inverse=True)[1].reshape(-1);path=root/'last.pth'
    opts={'original':torch.optim.AdamW(nets['original'].parameters(),lr=.00075,weight_decay=.03)}
    start=0;adapters=None;counts=torch.zeros(25,dtype=torch.float64,device='cuda');effects={};info={}
    if resume and path.exists():
        ck=load(path);start=ck['step'];check(ck['identity']==identity and 0<start<=TOTAL,'Wrong checkpoint')
        if ck['adapters'] is not None:
            adapters=branch(nets,opts,torch.zeros(3,5,6,1536,device='cuda'))
            adapters.load_state_dict(ck['adapters'])
        nets.load_state_dict(ck['nets']);counts=ck['counts'].cuda();info=ck['info']
        for key,opt in opts.items():opt.load_state_dict(ck['opt'][key])
        effects={k:v.cuda() for k,v in ck['effects'].items()};del ck;log(root,'resume',step=start)
    if smoke:
        ids=shuffled(p.fit,SEED+2)[:30];b=next(iter(loader.order(ids)));args=batch(b,gid[ids])
        for t in (1,390):step(p,nets,opts,None,*args,t,False)
        bases,rec=sketch(p,nets['original'],gid,loader,root,True);adapters=branch(nets,opts,bases)
        val,_,stats,_,_=step(p,nets,opts,adapters,*args,779,True)
        check(torch.isfinite(val).all() and len(stats)==4,'Smoke')
        ctx=[study.prefix(p,v) for v in (args[0],args[0].flip(-1))]
        for k,a in adapters.items():
            x=visual(p,ctx,a.delta());check(torch.equal(x,visual(p,ctx,merged=study.merge(p,a))),'Merged drift')
            exact_path(p,nets[k],x)
        check(len({digest_state(a.B) for a in adapters.values()})==4,'Inactive treatment')
        print('TRAIN_OK',identity,rec['max_error'],torch.cuda.max_memory_reserved()//2**20,flush=True);return
    for e in range(start//STEPS,4):
        order=shuffled(p.fit,SEED+e+1);names=[p.ds.samples[i].file_name for i in order]
        check(len(set(order))==len(order)==11646 and not set(names)&set(p.names),'Fit overlap')
        if e==2 and adapters is None:
            bases,rec=sketch(p,nets['original'],gid,loader,root,False);adapters=branch(nets,opts,bases)
            rec.update(basis={k:digest_state(v.A) for k,v in adapters.items()});atomic(root/'gradients.json',rec)
            log(root,'fork',step=778,warm=rec['warm'],order=rec['order'],overlap=rec['half_overlap'])
        offset=max(0,start-e*STEPS);pos=offset*30;nets.train()
        for j,b in enumerate(loader.order(order[pos:]),offset):
            n=check_batch_names([b],names,pos);t=e*STEPS+j+1;args=batch(b,gid[order[pos:pos+n]])
            val,pairs,stats,shifts,lr=step(p,nets,opts,adapters,*args,t,t in (779,900,1167,1200,1556))
            if pairs is not None:counts+=pairs
            for k,r in shifts.items():
                if k not in effects:effects[k]=torch.zeros_like(r,dtype=torch.float64)
                effects[k]+=r
            if stats:info[str(t)]=stats
            pos+=n
            if j==0 or t%50==0 or pos==len(order):
                values=val.tolist();check(np.isfinite(values).all(),'Nonfinite loss')
                log(root,'update',step=t,n=pos,epoch=e+1,objective=values,lr=lr,peak_mib=torch.cuda.max_memory_reserved()//2**20)
            if t%50==0 or pos==len(order):
                verify_space(root,p.opt);atomic(path,dict(identity=identity,step=t,nets=nets.state_dict(),counts=counts,
                    adapters=adapters.state_dict() if adapters is not None else None,info=info,effects=effects,
                    opt={k:w.state_dict() for k,w in opts.items()}))
        check(pos==11646,'Partial epoch');log(root,'coverage',step=t,n=pos,epoch=e+1,order=object_sha256(order),pairs=counts.tolist())
    ck=load(path);check(ck['step']==TOTAL and digest_state(ck['nets'])==digest_state(nets.state_dict()) and
       digest_state(ck['adapters'])==digest_state(adapters.state_dict()),'Checkpoint mismatch')
    nets.load_state_dict(ck['nets']);adapters.load_state_dict(ck['adapters'])
    atomic(root/'alignment.json',dict(probes=info,steps=TOTAL-778,observed={k:(v/(TOTAL-778)).tolist() for k,v in effects.items()}))
    return adapters


@torch.no_grad()
def evaluate(p,nets,adapters,root,m):
    from fate_oia.engine.ci26_base import OrderedImages,log,truth
    from fate_oia.engine.ci27_replay import atomic_npz
    from fate_oia.engine.train_ci26 import check_batch_names
    nets.eval();adapters.eval();loader=OrderedImages(p.ds,p.cfg,30,3,SEED+1);record={};pos=0
    combined={k:study.merge(p,a) for k,a in adapters.items()}
    def add(key,v):record.setdefault(key,[]).append(torch.stack(v.chunk(2),1).cpu().numpy())
    for b in loader.order(p.outer):
        n=check_batch_names([b],p.names,pos);check(np.array_equal(truth(b).numpy(),p.y[pos:pos+n]),'Label drift')
        im=b['image'].cuda(non_blocking=True);ctx=[study.prefix(p,v) for v in (im,im.flip(-1))]
        original=visual(p,ctx)
        for k,h in nets.items():
            raw=original if k=='original' else visual(p,ctx,merged=combined[k])
            if pos==0:exact_path(p,h,raw)
            if k!='original':
                check(torch.equal(raw,visual(p,ctx,adapters[k].delta())),'Merged-mode drift')
                add(k+'_off',diag.old.predict(p.mod,h,original,'paired')[1]['z'])
            if k in ('role','sham'):
                for j in range(3):
                    edited=visual(p,ctx,adapters[k].delta(j))
                    add(k+'_off'+str(j),diag.old.predict(p.mod,h,edited,'paired')[1]['z'])
            s=diag.extract(p.mod,h,raw,False);live,aux,_,_=diag.read(p.mod,h,s,s['live'])
            check((aux['aa'].gt(0).sum(-1)==96).all() and (s['ar'].gt(0).sum(-1)==48).all(),'Wrong budget')
            add(k+'_views',live['z']);add(k+'_field',s['field']['z'])
            control,ctl,_,_=diag.read(p.mod,h,s,s['static']);add(k+'_static',control['z'][:,:4])
            add(k+'_changed',(aux['aa'].gt(0)&ctl['aa'].eq(0)).sum(-1).byte())
            for mode in ('misroute','no_cond','no_visual'):
                alt=diag.old.predict(p.mod,h,raw,'paired',mode)[1]['z']
                check(torch.equal(alt[:,4:],live['z'][:,4:]),'Predicate interference');add(k+'_'+mode,alt[:,:4])
            del s,raw
        pos+=n
        if pos==n or pos%300==0 or pos==len(p.outer):log(root,'eval',n=pos)
    check(pos==3124,'Partial evaluation');out={k:np.concatenate(v) for k,v in record.items()}
    with np.load('../ci29_ci33fine01/pred.npz',allow_pickle=False) as parent:
        for i,k in enumerate(('paired_native','paired_flip')):np.testing.assert_array_equal(out['original_views'][:,i],parent[k])
    scores={}
    for k,h in nets.items():
        f=h['field'];w=(f.signs*nn.functional.softplus(f.factor)).cpu().numpy();out[k+'_edges']=w
        if k!='original':out[k+'_basis']=adapters[k].A.cpu().numpy();out[k+'_write']=adapters[k].B.cpu().numpy()
        spec=dict(prior=m['prior'],groups=m['groups'],mirror=.25,reflect=dec.PI.tolist(),tau=m['tau'],edges=w.tolist())
        v=out[k+'_views'];prob=dec.sigmoid(axis.read(v[:,0],v[:,1],spec));bits=prob>=p.tau
        scores[k]=audit.evaluate(p.y.astype(bool),bits,prob,bits)['f1']
    return scores,atomic_npz(root/'pred.npz',names=np.asarray(p.names),y=p.y.astype(bool),tau=p.tau,**out)


def run(root,resume,smoke):
    from fate_oia.engine.ci26_base import log,atomic,digest_state,object_sha256
    from fate_oia.engine.train_ci26 import verify_space
    p=prepare('pilot');ref=study.old.fresh(p)['paired'];nets=nn.ModuleDict({'original':ref})
    check(not set(np.array(p.groups)[p.fit])&set(np.array(p.groups)[[*p.cal,*p.outer]]),'Overlap')
    labels=np.asarray([p.ds.samples[i].action+p.ds.samples[i].reason for i in p.fit],bool)
    m=dict(plan=study.PLAN,seed=SEED,arms=list(study.ARMS),initial=digest_state(ref.state_dict()),public=p.public,
           source={f.name:sha(f) for f in sorted(Path(__file__).parent.glob('*.py'))},uses_test=False,feature_cache=False,
           split=[object_sha256(x) for x in (p.fit,p.cal,p.outer)],fit=len(p.fit),outer=len(p.outer),task_init='fresh',
           tau=p.tau.tolist(),prior=ref['field'].prior.tolist(),groups=grammar(labels)[:2],head_params=sum(x.numel() for x in ref.parameters()),
           extra_params=[0,11520,11520,11520,11520],primary='role')
    m['identity']=object_sha256(m)
    if smoke:return train(p,nets,root,m['identity'],False,True)
    if resume:check(read(root/'manifest.json')==m,'Resume mismatch')
    else:atomic(root/'manifest.json',m)
    log(root,'init',identity=m['identity'],free_mib=verify_space(root,p.opt))
    adapters=train(p,nets,root,m['identity'],resume,False)
    trained={k:digest_state(h.state_dict()) for k,h in nets.items()};check(trained['original']==PARENT,'Original drift')
    projected={k:digest_state(a.state_dict()) for k,a in adapters.items()};scores,hsh=evaluate(p,nets,adapters,root,m)
    check(all(trained[k]==digest_state(v.state_dict()) for k,v in nets.items()) and digest_state(p.backbone.state_dict())==p.public and
          all(projected[k]==digest_state(v.state_dict()) for k,v in adapters.items()),'Weight drift')
    atomic(root/'COMPLETE.json',dict(identity=m['identity'],n=3124,steps=TOTAL,exact=True,merged=True,scores=scores,trained=trained,
          projected=projected,checkpoint=sha(root/'last.pth'),files={'pred.npz':hsh,'gradients.json':sha(root/'gradients.json'),
          'alignment.json':sha(root/'alignment.json')}))
    log(root,'complete',scores=scores,digest=hsh)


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
