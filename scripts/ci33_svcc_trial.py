"""Matched single-checkpoint predicate supervision trial. No development images or labels."""
import argparse
import copy
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import ci33_mjs_trial as runner
import ci33_svcc as study
from ci29_parent import SEED,prepare,read,sha,check
from ci33_moments import grammar


def deploy(h):
    out=copy.deepcopy(h)
    for attr in ('intercept','content'):
        if hasattr(out['detail'],attr):delattr(out['detail'],attr)
    return out


def configure(p,labels):
    from fate_oia.engine.train_ci26 import shuffled
    target,stats=study.donors(labels,np.asarray(p.groups)[p.fit])
    check(all(r['changed']==r['unconstrained_max']>0 for r in stats),'Donor feasibility')
    index={j:i for i,j in enumerate(p.fit)}
    p.orders=[np.array([index[j] for j in shuffled(p.fit,SEED+e+1)]) for e in range(4)]
    p.target=torch.tensor(target,device='cuda',dtype=torch.float32)
    p.original=torch.tensor(labels,device='cuda',dtype=torch.float32)
    return stats


def step(p,nets,opt,b,g,t,probe):
    from fate_oia.engine.ci26_base import truth
    if t>runner.STEPS:
        e,j=divmod(t-1,runner.STEPS)
        idx=p.orders[e][30*j:30*(j+1)]
        check(torch.equal(p.original[idx],truth(b).cuda()),'Donor misalignment')
        p.source_y=torch.cat((p.target[idx],p.target[idx][:,study.old.dual.FLIP]))
    return BASE_STEP(p,nets,opt,b,g,t,probe)


BASE_STEP=runner.step


def smoke_test(p,nets,identity):
    from fate_oia.engine.ci26_base import OrderedImages,digest_state
    opt=torch.optim.AdamW(nets.parameters(),lr=.00075,weight_decay=.03)
    ids=[p.fit[j] for j in p.orders[1][:30]]
    b=next(iter(OrderedImages(p.ds,p.cfg,30,1,SEED).order(ids)))
    g=np.unique(p.groups,return_inverse=True)[1].reshape(-1)[ids]
    for t in (1,390):
        val,info,_,_=step(p,nets,opt,b,g,t,True)
        check(torch.isfinite(val).all() and set(info)==set(study.ARMS),'Probe arms')
        if t==1:check(len(set(val.tolist()))==1,'Warmup')
    for k in study.ARMS[1:]:
        q=info[k]
        check(min(q['kv'],q['pos'],q['bias'],q['pairs'])>0 and q['budget'] and not q['shortcut'],'Lost visual gradient')
    check(len({digest_state(h.state_dict()) for h in nets.values()})==len(nets),'Identical updates')
    raw=runner.encode(p,b['image'].cuda())
    with torch.no_grad():
        for h in nets.values():
            compact=deploy(h)
            a,b=[study.old.predict(p.mod,net,raw,'paired')[1]['z'] for net in (h,compact)]
            check(torch.equal(a,b),'Auxiliary parameters reached deployment')
    print('TRAIN_OK',identity,info,torch.cuda.max_memory_reserved()//2**20,flush=True)


@torch.no_grad()
def evaluate(p,nets,root,m):
    from fate_oia.engine.ci26_base import OrderedImages,log,truth,digest_state
    from fate_oia.engine.ci27_replay import atomic_npz
    from fate_oia.engine.train_ci26 import check_batch_names
    loader=OrderedImages(p.eval_ds,p.cfg,30,3,SEED+1)
    nets.eval()
    deployment={k:deploy(h) for k,h in nets.items()}
    records={}
    def add(name,v):records.setdefault(name,[]).append(torch.stack(v.chunk(2),1).cpu().numpy())
    pos=0
    for b in loader.order(p.outer):
        n=check_batch_names([b],p.names,pos)
        check(np.array_equal(truth(b).numpy(),p.y[pos:pos+n]),'Labels')
        raw=runner.encode(p,b['image'].cuda(non_blocking=True))
        for k,h in deployment.items():
            s=runner.diag.extract(p.mod,h,raw,False)
            loc,aux,_,_=runner.diag.read(p.mod,h,s,s['live'])
            check((aux['aa'].gt(0).sum(-1)==96).all() and (s['ar'].gt(0).sum(-1)==48).all(),'Original budget')
            add(k+'_views',loc['z'])
            if k in ('original','svcc'):
                add(k+'_static',runner.diag.read(p.mod,h,s,s['static'])[0]['z'][:,:4])
                add(k+'_field',s['field']['z'])
                add(k+'_misroute',study.old.predict(p.mod,h,raw,'paired','misroute')[1]['z'][:,:4])
            if k!='original':
                e,_,a=study.pure(nets[k],raw)
                check((a.gt(0).sum(-1)==48).all(),'Pure budget')
                add(k+'_visual',e)
                add(k+'_overlap',(s['ar'].gt(0)&a.gt(0)).sum(-1).byte())
            if not pos or k=='svcc':
                ref=study.old.predict(p.mod,nets[k],raw,'paired')[1]['z']
                check(torch.equal(loc['z'],ref),'Deployment mismatch')
        pos+=n
        if pos==n or pos%900==0 or pos==len(p.outer):log(root,'eval',n=pos)
    check(pos==3124,'Missing images')
    out={k:np.concatenate(v) for k,v in records.items()}
    with np.load('../ci29_ci33fine01/pred.npz',allow_pickle=False) as f:
        for i,key in enumerate(('paired_native','paired_flip')):
            np.testing.assert_array_equal(out['original_views'][:,i],f[key])
    scores={}
    for k,h in deployment.items():
        f=h['field']
        w=out[k+'_edges']=(f.signs*F.softplus(f.factor)).cpu().numpy()
        spec=dict(prior=m['prior'],groups=m['groups'],mirror=.25,reflect=runner.dec.PI.tolist(),tau=m['tau'],edges=w.tolist())
        v=out[k+'_views']
        prob=runner.dec.sigmoid(runner.axis.read(v[:,0],v[:,1],spec))
        bits=prob>=p.tau
        scores[k]=runner.audit.evaluate(p.y.astype(bool),bits,prob,bits)['f1']
    checksum=atomic_npz(root/'pred.npz',names=np.asarray(p.names),y=p.y.astype(bool),tau=p.tau,**out)
    return scores,checksum,{k:digest_state(h.state_dict()) for k,h in deployment.items()}


def run(root,resume,smoke):
    from fate_oia.engine.ci26_base import log,atomic,digest_state,object_sha256
    from fate_oia.engine.train_ci26 import verify_space
    p=prepare('pilot')
    ref=study.old.fresh(p)['paired']
    nets=study.build(ref)
    split=[p.fit,p.cal,p.outer]
    sources=[set(np.asarray(p.groups)[q]) for q in split]
    check([len(q) for q in split]==[11646,1312,3124] and all(not sources[i]&sources[j] for i,j in [(0,1),(0,2),(1,2)]),'Split')
    labels=np.asarray([p.ds.samples[i].action+p.ds.samples[i].reason for i in p.fit],bool)
    stats=configure(p,labels)
    init={k:digest_state(deploy(h).state_dict()) for k,h in nets.items()}
    full={k:digest_state(h.state_dict()) for k,h in nets.items()}
    check(len(set(init.values()))==1 and len({full[k] for k in study.ARMS[1:]})==1,'Initialization')
    m=dict(plan=study.PLAN,seed=SEED,arms=list(nets),initial=init,extended=full,public=p.public,donors=stats,
           source={f.name:sha(f) for f in sorted(Path(__file__).parent.glob('*.py'))},
           split=[object_sha256(q) for q in split],fit=len(p.fit),outer=len(p.outer),uses_test=False,
           feature_cache=False,task_init='fresh',tau=p.tau.tolist(),prior=ref['field'].prior.tolist(),groups=grammar(labels)[:2],
           parameters={k:sum(v.numel() for v in h.parameters()) for k,h in nets.items()})
    m['identity']=object_sha256(m)
    prev=runner.study
    try:
        runner.study,runner.step=study,step
        if smoke:return smoke_test(p,nets,m['identity'])
        if resume:check(read(root/'manifest.json')==m,'Resume mismatch')
        else:atomic(root/'manifest.json',m)
        log(root,'init',identity=m['identity'],free_mib=verify_space(root,p.opt))
        runner.train(p,nets,root,m['identity'],resume,False)
    finally:
        runner.study,runner.step=prev,BASE_STEP
    trained={k:digest_state(h.state_dict()) for k,h in nets.items()}
    check(trained['original']==runner.PARENT,'Original drift')
    scores,checksum,deployed=evaluate(p,nets,root,m)
    check(all(trained[k]==digest_state(h.state_dict()) for k,h in nets.items()) and digest_state(p.backbone.state_dict())==p.public,'Drift')
    atomic(root/'COMPLETE.json',dict(identity=m['identity'],n=3124,steps=runner.TOTAL,exact=True,scores=scores,trained=trained,
           deployed=deployed,checkpoint=sha(root/'last.pth'),files={'pred.npz':checksum,'gradients.json':sha(root/'gradients.json'),
                                                              'alignment.json':sha(root/'alignment.json')}))
    log(root,'complete',scores=scores,digest=checksum)


if __name__=='__main__':
    import msvcrt
    from fate_oia.engine.ci26_base import log
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    if args.smoke:run(**vars(args))
    else:
        args.root.mkdir(exist_ok=args.resume)
        check(not (args.root/'COMPLETE.json').exists(),'Completed')
        with (args.root/'lock').open('a+b') as lock:
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            try:run(**vars(args))
            except Exception as exc:
                log(args.root,'failed',message=str(exc)[:420])
                raise
            finally:lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)
