"""Independent single-head training arms, one shared frozen RGB encoder pass per batch."""
import argparse
import copy
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from ci29_parent import check,prepare,read,sha,SEED
from ci33_trial import encode,STEPS,TOTAL
from ci33_moments import grammar
from ci33_square_trial import intervention
import ci33_ordered as ordered
import ci33_quartets as square
import ci33_acr as recipe
import ci33_increment as diag
import ci33_axis as axis
import ci30_audit as audit
import ci30_predicate as dec

PARENT='0a748ed2db922ad9297da052df107c3c5a873419a5cec670417d3435ecf380b3'


def step(p,nets,opt,batch,groups,t,probe):
    from fate_oia.engine.ci26_base import truth
    y=truth(batch).cuda();y=torch.cat((y,y[:,diag.dual.FLIP]))
    raw=encode(p,batch['image'].cuda(non_blocking=True));g=torch.as_tensor(groups,device='cuda').repeat(2)
    prog=t/TOTAL;lr=.00075*min(1.,prog/.08)*(.55+.45*math.cos(math.pi*max(0.,prog-.08)/.92))
    opt.param_groups[0]['lr']=lr;opt.zero_grad(set_to_none=True)
    losses=[];info={};stats={};grad={}
    for arm,h in nets.items():
        f=h['field']
        if t<=STEPS:loss=diag.dual.task(p.mod,f(raw),y,f.prior)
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
    for k,v in grad.items():
        info[k]['distance']={j:float((v-u).norm()/u.norm().clamp_min(1.e-8)) for j,u in grad.items()}
    opt.step()
    return torch.stack(losses),info,stats,lr


def train(p,nets,root,identity,resume,smoke):
    from fate_oia.engine.ci26_base import OrderedImages,log,load,atomic,digest_state,object_sha256,truth
    from fate_oia.engine.train_ci26 import verify_space,shuffled,check_batch_names
    opt=torch.optim.AdamW(nets.parameters(),lr=.00075,weight_decay=.03);path=root/'last.pth';start=0;totals={}
    if resume and path.exists():
        ck=load(path);start=ck['step'];check(ck['identity']==identity and 0<start<=TOTAL,'Resume')
        nets.load_state_dict(ck['nets']);opt.load_state_dict(ck['opt']);totals={k:v.cuda() for k,v in ck['totals'].items()};del ck
        log(root,'resume',step=start)
    gid=np.unique(p.groups,return_inverse=True)[1].reshape(-1);loader=OrderedImages(p.ds,p.cfg,30,1 if smoke else 4,SEED)
    if smoke:
        # Recreate the actual batch which triggered the v1 integer-mask regression.
        ids=shuffled(p.fit,SEED+2)[194*30:195*30]
        b=next(iter(loader.order(ids)));y=truth(b).cuda();y=torch.cat((y,y[:,diag.dual.FLIP]))
        groups=torch.as_tensor(gid[ids],device='cuda').repeat(2)
        bank,v,_=recipe.donors(y,groups,584);check(int(v.sum())==222,'Wrong regression batch')
        print('MASK_584',int(v.sum()),{k:[int((groups[ix]==groups[:,None])[index].sum())
              for index in (v,v.long())] for k,ix in bank.items()},flush=True)
        val,info,_,_=step(p,nets,opt,b,gid[ids],584,True)
        check(torch.isfinite(val).all() and set(info)==set(nets),'Invalid smoke')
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
                verify_space(root,p.opt);atomic(path,dict(identity=identity,step=t,nets=nets.state_dict(),opt=opt.state_dict(),totals=totals))
        check(pos==len(order),'Coverage')
        log(root,'coverage',epoch=e+1,n=pos,step=t,order=object_sha256(order),totals={k:v.tolist() for k,v in totals.items()})
    ck=load(path);check(ck['step']==TOTAL and digest_state(ck['nets'])==digest_state(nets.state_dict()),'Checkpoint')
    nets.load_state_dict(ck['nets'])


@torch.no_grad()
def evaluate(root,p,nets,m):
    from fate_oia.engine.ci26_base import OrderedImages,log,truth
    from fate_oia.engine.ci27_replay import atomic_npz
    from fate_oia.engine.train_ci26 import check_batch_names
    loader=OrderedImages(p.eval_ds,p.cfg,30,3,SEED+1);nets.eval();record={}
    g=np.asarray([Path(n).stem.split('_')[0] for n in p.names]);gid=np.unique(g,return_inverse=True)[1].reshape(-1)
    rows=square.plan(p.y,g);square.validate(rows,p.y,g)
    bank={}
    def add(name,v):record.setdefault(name,[]).append(v.cpu().numpy())
    for stage,ids in [('eval',np.arange(len(g)))]:
        names=[p.names[i] for i in ids];pos=0
        for b in loader.order([p.outer[i] for i in ids]):
            n=check_batch_names([b],names,pos);idx=ids[pos:pos+n];check(np.array_equal(truth(b).numpy(),p.y[idx]),'Labels')
            raw=encode(p,b['image'].cuda(non_blocking=True));group=torch.as_tensor(gid[idx],device='cuda')
            for arm,h in nets.items():
                s=diag.extract(p.mod,h,raw,False)
                ordered.append(bank,arm,s)
                live,aux,_,_=diag.read(p.mod,h,s,s['live']);add(arm+'_views',torch.stack(live['z'].chunk(2),1))
                q,_,valid,other=diag.cross_query(h['detail'],s,group,SEED+pos,False)
                check(valid.all() and (group[other[:n]]!=group[:,None]).all() and torch.equal(other[n:],other[:n,diag.PI]+n),'Donor')
                if arm=='original':
                    donor=other;add('donor',other[:n]+pos);add('donor_flip',other[n:]-n+pos)
                else:check(torch.equal(other,donor),'Donor drift')
                for mode,query,c in [('static',s['static'],s['c']),('same',q,s['c']),('no_product',s['live'],torch.zeros_like(s['c']))]:
                    _,delta,att=intervention(h,s,query,c)
                    f=h['field'];new=p.mod.addon.marginal(s['energy']+delta@f.states.T,f.states)
                    add(arm+'_'+mode,torch.stack(new.chunk(2),1))
                    if mode=='same':add(arm+'_common',torch.stack(((aux['aa']>0)&(att>0)).sum(-1).byte().chunk(2),1))
            pos+=n;del raw
            if pos==n or pos%900==0 or pos==len(ids):log(root,stage,n=pos)
        check(pos==len(ids),'Coverage')
    out={k:np.concatenate(v) for k,v in record.items()};y=p.y.astype(bool);scores={}
    with np.load('../ci29_ci33fine01/pred.npz',allow_pickle=False) as prev:
        for i,k in enumerate(['paired_native','paired_flip']):np.testing.assert_array_equal(out['original_views'][:,i],prev[k])
    del loader
    out.update(ordered.crossover(root,p,nets,rows,bank,{k:out[k+'_views'] for k in nets}))
    for arm,h in nets.items():
        f=h['field'];v=out[arm+'_views'];w=(f.signs*nn.functional.softplus(f.factor)).cpu().numpy();out[arm+'_edges']=w
        spec=dict(prior=m['prior'],groups=m['groups'],tau=m['tau'],mirror=.25,reflect=dec.PI.tolist(),edges=w.tolist())
        for mode in ('live','static','same','no_product','no_kl'):
            views=v.copy()
            if mode in ('static','same','no_product'):views[:,:,:4]=out[arm+'_'+mode]
            z=axis.read(views[:,0],views[:,1],spec,'off' if mode=='no_kl' else 'joint')
            prob=dec.sigmoid(z);bits=prob>=p.tau;scores[arm+'_'+mode]=audit.evaluate(y,bits,prob,bits)['f1']
    return scores,atomic_npz(root/'pred.npz',names=np.asarray(p.names),y=y,tau=p.tau,rows=rows,**out)


def run(root,smoke,resume):
    from fate_oia.engine.ci26_base import log,atomic,digest_state,object_sha256
    from fate_oia.engine.train_ci26 import verify_space
    p=prepare('pilot');ref=diag.old.fresh(p)['paired'];nets=nn.ModuleDict({k:copy.deepcopy(ref) for k in recipe.ARMS})
    check(not set(np.array(p.groups)[p.fit])&set(np.array(p.groups)[p.outer]),'Source overlap')
    labels=np.asarray([p.ds.samples[i].action+p.ds.samples[i].reason for i in p.fit],bool)
    initial={k:digest_state(v.state_dict()) for k,v in nets.items()};check(len(set(initial.values()))==1,'Unpaired')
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
    check(trained['original']==PARENT,'Original training drift');scores,digest=evaluate(root,p,nets,m)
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
