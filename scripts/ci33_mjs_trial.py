"""Matched four-epoch runs of the original architecture under five supervision rules."""
import argparse
import copy
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
import ci30_predicate as dec
import ci30_audit as audit
import ci33_mjs as study
import ci33_increment as diag
import ci33_axis as axis
from ci29_parent import SEED,prepare,read,sha,check
from ci33_moments import grammar
from ci33_trial import encode,STEPS,TOTAL

PARENT='0a748ed2db922ad9297da052df107c3c5a873419a5cec670417d3435ecf380b3'


@torch.no_grad()
def exact_path(p,h,raw):
    field,local,aux,z,both=diag.old.predict(p.mod,h,raw,'paired')
    s=diag.extract(p.mod,h,raw,False);q,a,v,j=diag.read(p.mod,h,s,s['live'])
    for x,y in [(field['z'],s['field']['z']),(local['z'],q['z']),(aux['ar'],s['ar']),
                (aux['aa'],a['aa']),(z,v),(both,j)]:
        check(torch.equal(x,y),'Diagnostic path drift')


def step(p,nets,opt,b,g,t,probe):
    from fate_oia.engine.ci26_base import truth
    y=truth(b).cuda();y=torch.cat((y,y[:,diag.dual.FLIP]));group=torch.as_tensor(g,device='cuda').repeat(2)
    raw=encode(p,b['image'].cuda(non_blocking=True));r=t/TOTAL
    lr=.00075*min(1.,r/.08)*(.55+.45*math.cos(math.pi*max(0.,r-.08)/.92))
    opt.param_groups[0]['lr']=lr;opt.zero_grad(set_to_none=True);loss=[];info={};pairs={}
    for k,h in nets.items():
        value,record,counts=study.objective(p,h,raw,y,group,k,t>STEPS,probe)
        value.backward();loss.append(value.detach())
        if counts is not None:pairs[k]=counts.detach()
        if record:info[k]=record
        f=h['field'];rp=[*f.r.parameters(),f.bias];skip={id(v) for v in rp}
        blocks=[[v for v in f.parameters() if id(v) not in skip],rp]
        if t>STEPS:blocks.append(list(h['detail'].parameters()))
        for block in blocks:nn.utils.clip_grad_norm_(block,1.,error_if_nonfinite=True)
    check(not any(v.grad is not None for v in p.backbone.parameters()),'Backbone gradient')
    opt.step();return torch.stack(loss),info,pairs,lr


def train(p,nets,root,identity,resume,smoke):
    from fate_oia.engine.ci26_base import OrderedImages,load,log,digest_state,atomic,object_sha256
    from fate_oia.engine.train_ci26 import shuffled,verify_space,check_batch_names
    opt=torch.optim.AdamW(nets.parameters(),lr=.00075,weight_decay=.03);path=root/'last.pth'
    start=0;totals={};gid=np.unique(p.groups,return_inverse=True)[1].reshape(-1)
    if resume and path.exists():
        ck=load(path);start=ck['step'];check(ck['identity']==identity and 0<start<=TOTAL,'Wrong resume')
        nets.load_state_dict(ck['nets']);opt.load_state_dict(ck['opt'])
        totals={k:v.cuda() for k,v in ck['totals'].items()};del ck;log(root,'resume',step=start)
    loader=OrderedImages(p.ds,p.cfg,30,1 if smoke else 4,SEED)
    if smoke:
        ids=shuffled(p.fit,SEED+2)[:30];b=next(iter(loader.order(ids)))
        for t in (1,390):
            v,d,_,_=step(p,nets,opt,b,gid[ids],t,True)
            check(torch.isfinite(v).all() and set(d)>=set(study.ARMS[1:]),'Smoke')
        raw=encode(p,b['image'].cuda(non_blocking=True))
        for h in nets.values():exact_path(p,h,raw)
        check(len({digest_state(h.state_dict()) for h in nets.values()})==5,'Identical updates')
        print('TRAIN_OK',identity,d,torch.cuda.max_memory_reserved()//2**20,flush=True);return
    for e in range(start//STEPS,4):
        order=shuffled(p.fit,SEED+e+1);names=[p.ds.samples[i].file_name for i in order]
        check(len(set(order))==len(order)==11646 and not set(names)&set(p.names),'Fit overlap')
        offset=max(0,start-e*STEPS);pos=offset*30;nets.train()
        for j,b in enumerate(loader.order(order[pos:]),offset):
            n=check_batch_names([b],names,pos);t=e*STEPS+j+1
            val,stats,pairs,lr=step(p,nets,opt,b,gid[order[pos:pos+n]],t,t in (1,390,584,1200))
            for k,v in pairs.items():
                if k not in totals:totals[k]=torch.zeros_like(v,dtype=torch.float64)
                totals[k]+=v
            if stats:
                if t in (390,584):atomic(root/('gradients.json' if t==390 else 'alignment.json'),stats)
                log(root,'probe',step=t,stats=stats)
            pos+=n
            if j==0 or t%100==0 or pos==len(order):
                values=val.tolist();check(np.isfinite(values).all(),'Nonfinite loss')
                log(root,'update',epoch=e+1,step=t,n=pos,objective=values,lr=lr,peak_mib=torch.cuda.max_memory_reserved()//2**20)
            if t%100==0 or pos==len(order):
                verify_space(root,p.opt);atomic(path,dict(identity=identity,step=t,nets=nets.state_dict(),opt=opt.state_dict(),totals=totals))
        check(pos==len(order),'Partial epoch')
        log(root,'coverage',epoch=e+1,n=pos,step=t,order=object_sha256(order),totals={k:v.tolist() for k,v in totals.items()})
    ck=load(path);check(ck['step']==TOTAL and digest_state(ck['nets'])==digest_state(nets.state_dict()),'Checkpoint')
    nets.load_state_dict(ck['nets'])


@torch.no_grad()
def evaluate(p,nets,root,m):
    from fate_oia.engine.ci26_base import OrderedImages,log,truth
    from fate_oia.engine.ci27_replay import atomic_npz
    from fate_oia.engine.train_ci26 import check_batch_names
    loader=OrderedImages(p.eval_ds,p.cfg,30,3,SEED+1);nets.eval();record={}
    def add(k,v):record.setdefault(k,[]).append(torch.stack(v.chunk(2),1).cpu().numpy())
    cal=[p.ds.samples[i].file_name for i in p.cal];pos=0;labels=[]
    for b in loader.order(p.cal):
        pos+=check_batch_names([b],cal,pos);labels.append(truth(b).bool().cpu().numpy())
        raw=encode(p,b['image'].cuda(non_blocking=True))
        add('cal_views',diag.old.predict(p.mod,nets['original'],raw,'paired')[1]['z'])
    check(pos==1312 and not set(cal)&set(p.names),'Calibration overlap');log(root,'placebo',n=pos)
    pos=0
    for b in loader.order(p.outer):
        n=check_batch_names([b],p.names,pos);check(np.array_equal(truth(b).numpy(),p.y[pos:pos+n]),'Label mismatch')
        raw=encode(p,b['image'].cuda(non_blocking=True))
        for k,h in nets.items():
            if pos==0:exact_path(p,h,raw)
            s=diag.extract(p.mod,h,raw,False);live,aux,_,_=diag.read(p.mod,h,s,s['live'])
            add(k+'_views',live['z']);add(k+'_field',s['field']['z'])
            check((aux['aa'].gt(0).sum(-1)==96).all() and (s['ar'].gt(0).sum(-1)==48).all(),'Budget')
            static,ctl,_,_=diag.read(p.mod,h,s,s['static']);add(k+'_static',static['z'][:,:4])
            add(k+'_changed',(aux['aa'].gt(0)&ctl['aa'].eq(0)).sum(-1).byte())
            for mode in ('misroute','no_cond','no_visual'):
                alt=diag.old.predict(p.mod,h,raw,'paired',mode)[1]['z']
                check(torch.equal(alt[:,4:],live['z'][:,4:]),'Raw predicate interference')
                add(k+'_'+mode,alt[:,:4])
        pos+=n;del raw,s
        if pos==n or pos%900==0 or pos==len(p.outer):log(root,'eval',n=pos)
    check(pos==3124,'Partial evaluation');out={k:np.concatenate(v) for k,v in record.items()}
    with np.load('../ci29_ci33fine01/pred.npz',allow_pickle=False) as parent:
        for i,k in enumerate(('paired_native','paired_flip')):np.testing.assert_array_equal(out['original_views'][:,i],parent[k])
    scores={}
    for k,h in nets.items():
        f=h['field'];w=(f.signs*nn.functional.softplus(f.factor)).cpu().numpy();out[k+'_edges']=w
        spec=dict(prior=m['prior'],groups=m['groups'],mirror=.25,reflect=dec.PI.tolist(),tau=m['tau'],edges=w.tolist())
        v=out[k+'_views'];prob=dec.sigmoid(axis.read(v[:,0],v[:,1],spec));bits=prob>=p.tau
        scores[k]=audit.evaluate(p.y.astype(bool),bits,prob,bits)['f1']
    return scores,atomic_npz(root/'pred.npz',names=np.asarray(p.names),y=p.y.astype(bool),tau=p.tau,
                             cal_names=np.asarray(cal),cal_y=np.concatenate(labels),**out)


def run(root,resume,smoke):
    from fate_oia.engine.ci26_base import log,atomic,digest_state,object_sha256
    from fate_oia.engine.train_ci26 import verify_space
    p=prepare('pilot');ref=diag.old.fresh(p)['paired'];nets=nn.ModuleDict({k:copy.deepcopy(ref) for k in study.ARMS})
    check(not set(np.array(p.groups)[p.fit])&set(np.array(p.groups)[[*p.cal,*p.outer]]),'Prefix overlap')
    labels=np.asarray([p.ds.samples[i].action+p.ds.samples[i].reason for i in p.fit],bool)
    tables=study.compile_tables(labels);p.tables=study.tensors(tables,'cuda')
    check([(r['native'],len(r['states']),len(r['severed'])) for r in tables]==[(100,100,284),(217,290,908)],'State inventory')
    initial={k:digest_state(v.state_dict()) for k,v in nets.items()};check(len(set(initial.values()))==1,'Initial drift')
    m=dict(plan=study.PLAN,seed=SEED,arms=list(nets),initial=initial,public=p.public,
           source={f.name:sha(f) for f in sorted(Path(__file__).parent.glob('*.py'))},
           split=[object_sha256(s) for s in (p.fit,p.cal,p.outer)],fit=len(p.fit),outer=len(p.outer),uses_test=False,
           feature_cache=False,task_init='fresh',tau=p.tau.tolist(),prior=ref['field'].prior.tolist(),groups=grammar(labels)[:2],
           structure=[dict(ids=r['ids'],states=r['states'],counts=r['counts'],omega=r['omega']) for r in tables],
           parameters={k:sum(v.numel() for v in h.parameters()) for k,h in nets.items()})
    m['identity']=object_sha256(m)
    if smoke:return train(p,nets,root,m['identity'],False,True)
    if resume:check(read(root/'manifest.json')==m,'Resume mismatch')
    else:atomic(root/'manifest.json',m)
    log(root,'init',identity=m['identity'],free_mib=verify_space(root,p.opt))
    train(p,nets,root,m['identity'],resume,False);trained={k:digest_state(v.state_dict()) for k,v in nets.items()}
    check(trained['original']==PARENT,'Original training drift');scores,digest=evaluate(p,nets,root,m)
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
