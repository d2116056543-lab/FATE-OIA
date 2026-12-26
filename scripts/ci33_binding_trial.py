"""Fresh matched heads on the train-only split. One encoder pass per view, never an ensemble."""
import argparse
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
import ci29_parent as parent
from ci29_parent import check,read,sha,SEED
import ci30_predicate as decoder
import ci30_audit as audit
import ci33_binding as method
import ci33_axis as axis
from ci33_trial import STEPS,TOTAL,encode
from ci33_moments import grammar


def step(p,nets,opt,b,g,t,probe=False):
    from fate_oia.engine.ci26_base import truth
    progress=t/TOTAL;lr=.00075*min(1.,progress/.08)*(.55+.45*math.cos(math.pi*max(0.,progress-.08)/.92))
    opt.param_groups[0]['lr']=lr;opt.zero_grad(set_to_none=True)
    raw=encode(p,b['image'].cuda(non_blocking=True));y=truth(b).cuda();y=torch.cat((y,y[:,method.dual.FLIP]))
    g=torch.as_tensor(g,device='cuda').repeat(2);values=[];info={};cnt=None
    for arm,h in nets.items():
        loss,d,c=method.objective(p,h,raw,y,g,arm,t>STEPS,probe)
        if d:info[arm]=d
        if arm=='strata':cnt=c
        loss.backward();f=h['field'];r=[*f.r.parameters(),f.bias];skip={id(k) for k in r}
        blocks=[[v for v in f.parameters() if id(v) not in skip],r]
        if t>STEPS:blocks.append(list(h['detail'].parameters()))
        norms=[nn.utils.clip_grad_norm_(v,1.,error_if_nonfinite=True) for v in blocks]
        values.append(torch.stack([loss.detach(),torch.stack(norms).max()]))
    opt.step();return torch.stack(values),info,cnt,lr


def fit(p,nets,root,meta,resume):
    from fate_oia.engine.ci26_base import OrderedImages,log,atomic,load,digest_state,object_sha256
    from fate_oia.engine.train_ci26 import check_batch_names,shuffled,verify_space
    opt=torch.optim.AdamW(nets.parameters(),lr=.00075,weight_decay=.03)
    path=root/'last.pth';start=0;counts=torch.zeros(37,dtype=torch.float64,device='cuda')
    if resume and path.exists():
        ck=load(path);check(ck['identity']==meta['identity'] and 0<ck['step']<=TOTAL,'Resume identity')
        start=ck['step'];nets.load_state_dict(ck['nets']);opt.load_state_dict(ck['opt']);counts.copy_(ck['counts']);del ck
        log(root,'resume',step=start)
    grouped=np.unique(p.groups,return_inverse=True)[1].reshape(-1)
    loader=OrderedImages(p.ds,p.cfg,30,4,SEED)
    for e in range(start//STEPS,4):
        order=shuffled(p.fit,SEED+e+1);names=[p.ds.samples[i].file_name for i in order]
        check(len(set(order))==len(order)==11646 and not set(names)&set(p.names),'Fit split')
        offset=max(0,start-e*STEPS);pos=offset*30;nets.train()
        for j,b in enumerate(loader.order(order[pos:]),offset):
            n=check_batch_names([b],names,pos);t=e*STEPS+j+1
            out,diag,cnt,lr=step(p,nets,opt,b,grouped[order[pos:pos+n]],t,t==STEPS+1)
            if cnt is not None:counts+=cnt
            if diag:atomic(root/'gradients.json',diag)
            pos+=n
            if j==0 or t%100==0 or pos==11646:
                values=out[:,0].tolist();check(e>0 or len(set(values))==1,'Warmup not paired')
                log(root,'update',epoch=e+1,n=pos,step=t,objective=values,lr=lr,peak_mib=torch.cuda.max_memory_reserved()//2**20)
            if t%100==0 or pos==11646:
                verify_space(root,p.opt)
                atomic(path,dict(identity=meta['identity'],step=t,nets=nets.state_dict(),opt=opt.state_dict(),counts=counts))
        check(pos==11646,'Training coverage')
        log(root,'coverage',epoch=e+1,step=t,n=pos,order=object_sha256(order),counts=counts.tolist())
    ck=load(path);check(ck['step']==TOTAL and digest_state(nets.state_dict())==digest_state(ck['nets']),'Checkpoint')
    check(counts[:29].min()>0,'Missing training strata');nets.load_state_dict(ck['nets'])


@torch.no_grad()
def evaluate(p,nets,root,meta):
    from fate_oia.engine.ci26_base import OrderedImages,log,truth
    from fate_oia.engine.train_ci26 import check_batch_names
    from fate_oia.engine.ci27_replay import atomic_npz
    vals={};pos=0;nets.eval();loader=OrderedImages(p.eval_ds,p.cfg,30,3,SEED+1)
    def add(k,t):vals.setdefault(k,[]).append(t.cpu().numpy())
    for batch in loader.order(p.outer):
        n=check_batch_names([batch],p.names,pos)
        check(np.array_equal(truth(batch).cpu().numpy(),p.y[pos:pos+n]),'Label order')
        raw=encode(p,batch['image'].cuda(non_blocking=True))
        for arm,h in nets.items():
            for mode in (('live','mute','pooled','misroute') if arm=='bind' else ('live',)):
                _,local,aux,z=method.predict(p.mod,h,raw,arm,mode)
                key=arm if mode=='live' else 'bind_'+mode
                add(key+'_views',torch.stack(local['z'].chunk(2),1));add(key+'_forward',z[:n])
                if key=='bind':
                    for tag in ('amplitude','edges','visual','vote'):add('trace_'+tag,torch.stack(aux[tag].chunk(2),1))
        pos+=n;del raw
        if pos==n or pos%900==0 or pos==len(p.outer):log(root,'eval',n=pos)
    check(pos==len(p.names)==3124,'Missing rows')
    out={k:np.concatenate(v) for k,v in vals.items()};y=p.y.astype(bool);scores={}
    for arm,h in nets.items():
        f=h['field'];out[arm+'_edges']=(f.signs*nn.functional.softplus(f.factor)).cpu().numpy()
        check(np.array_equal(f.prior.cpu().numpy(),meta['prior']),'Training prior drift')
    for key in list(nets.keys())+['bind_mute','bind_pooled','bind_misroute']:
        k=key.split('_')[0] if key.startswith('bind_') else key
        v=out[key+'_views'];w=out[k+'_edges'];a,b=v[:,0],v[:,1]
        spec=dict(groups=meta['groups'],mirror=.25,edges=w.tolist(),prior=meta['prior'],tau=meta['tau'],reflect=decoder.PI.tolist())
        z=decoder.signed_readout(a,b,w,meta['prior'],mode='no_a')
        check(np.max(abs(z-out[key+'_forward']))<1.e-5,'Deployment mismatch')
        # Only the nine longitudinal reasons are replaced. No hidden action message.
        projected=axis.read(a,b,spec);q=z.copy();q[:,4:13]=projected[:,4:13]
        for tag,u in [(key,z),(key+'_kl',q)]+([('strata_both_kl',projected)] if key=='strata' else []):
            prob=decoder.sigmoid(u);bits=prob>=p.tau
            scores[tag]=audit.evaluate(y,bits,prob,bits)['f1']
    digest=atomic_npz(root/'pred.npz',names=np.asarray(p.names),y=y,tau=p.tau,**out)
    return scores,digest


def run(root,resume=False,smoke=False):
    from fate_oia.engine.ci26_base import OrderedImages,atomic,object_sha256,digest_state,log
    from fate_oia.engine.train_ci26 import verify_space
    p=parent.prepare('pilot');ref=method.old.fresh(p)['paired'];nets=method.build(ref);del ref
    y=np.asarray([p.ds.samples[i].action+p.ds.samples[i].reason for i in p.fit],bool)
    check(not set(np.array(p.groups)[p.fit])&set(np.array(p.groups)[p.outer]),'Source overlap')
    initial={k:digest_state(h.state_dict()) for k,h in nets.items()}
    check(len(set(list(initial.values())[1:]))==1,'Initialization mismatch')
    meta=dict(plan=method.PLAN,primary='bind',arms=list(nets.keys()),seed=SEED,initial=initial,task_init='fresh',
              public=p.public,uses_test=False,feature_cache=False,groups=grammar(y)[:2],prior=((y.sum(0)+1)/(len(y)+2)).astype('float32').tolist(),
              source={f.name:sha(f) for f in sorted(Path(__file__).parent.glob('*.py'))},split=[object_sha256(x) for x in (p.fit,p.cal,p.outer)],
              tau=p.tau.tolist(),params={k:sum(t.numel() for t in h.parameters()) for k,h in nets.items()})
    meta['identity']=object_sha256(meta)
    if smoke:
        opt=torch.optim.AdamW(nets.parameters(),lr=.00075,weight_decay=.03)
        b=next(iter(OrderedImages(p.ds,p.cfg,30,1,SEED).order(p.fit[:30])))
        g=np.unique(np.asarray(p.groups)[p.fit[:30]],return_inverse=True)[1].reshape(-1)
        out,diag,c,lr=step(p,nets,opt,b,g,STEPS+1,True)
        check(torch.isfinite(out).all() and set(diag)==set(nets.keys()),'Preflight')
        print('BIND_OK',meta['identity'],meta['params'],diag,torch.cuda.max_memory_reserved()//2**20,flush=True);return
    if resume:check(read(root/'manifest.json')==meta,'Wrong recovery plan')
    else:atomic(root/'manifest.json',meta)
    log(root,'init',identity=meta['identity'],free_mib=verify_space(root,p.opt))
    fit(p,nets,root,meta,resume);scores,digest=evaluate(p,nets,root,meta)
    check(digest_state(p.backbone.state_dict())==p.public and all(t.grad is None for t in p.backbone.parameters()),'Trunk changed')
    atomic(root/'COMPLETE.json',dict(identity=meta['identity'],n=3124,steps=TOTAL,exact=True,scores=scores,
            checkpoint=sha(root/'last.pth'),trained={k:digest_state(v.state_dict()) for k,v in nets.items()},
            files={'pred.npz':digest,'gradients.json':sha(root/'gradients.json')}))
    log(root,'complete',primary=scores['bind'],scores=scores,digest=digest)


if __name__=='__main__':
    import msvcrt
    from fate_oia.engine.ci26_base import log
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--resume',action='store_true')
    ap.add_argument('--smoke',action='store_true');args=ap.parse_args()
    if args.smoke:run(**vars(args))
    else:
        args.root.mkdir(exist_ok=args.resume);check(not (args.root/'COMPLETE.json').exists(),'Already complete')
        with (args.root/'lock').open('a+b') as lock:
            lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            try:run(**vars(args))
            except Exception as exc:
                log(args.root,'failed',message=str(exc)[:420]);raise
            finally:
                lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)
