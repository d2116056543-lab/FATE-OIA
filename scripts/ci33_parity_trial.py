"""Same-order RGB pilots for bilateral constraints, with and without parent protection."""
import argparse
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
import ci30_predicate as dec
import ci30_audit as audit
import ci33_parity as study
import ci33_increment as diag
import ci33_axis as axis
from ci29_parent import SEED,prepare,read,sha,check
from ci33_moments import grammar
from ci33_trial import encode,STEPS,TOTAL

PARENT='0a748ed2db922ad9297da052df107c3c5a873419a5cec670417d3435ecf380b3'


def step(p,nets,opt,b,groups,t,probe):
    from fate_oia.engine.ci26_base import truth
    y=truth(b).cuda();y=torch.cat((y,y[:,diag.dual.FLIP]))
    raw=encode(p,b['image'].cuda(non_blocking=True))
    g=torch.as_tensor(groups,device='cuda').repeat(2);r=t/TOTAL
    lr=.00075*min(1.,r/.08)*(.55+.45*math.cos(math.pi*max(0.,r-.08)/.92))
    opt.param_groups[0]['lr']=lr;opt.zero_grad(set_to_none=True)
    loss=[];report={};stats={}
    for arm,h in nets.items():
        f=h['field']
        if t<=STEPS:
            v=diag.dual.task(p.mod,f(raw),y,f.prior);v.backward()
        else:
            v,info,stats[arm]=study.backward(p,h,raw,y,g,arm,probe)
            if info:report[arm]=info
        rp=[*f.r.parameters(),f.bias];skip={id(q) for q in rp}
        groups_to_clip=[[q for q in f.parameters() if id(q) not in skip],rp]
        if t>STEPS:groups_to_clip.append(list(h['detail'].parameters()))
        if t>STEPS and 'pair' in h:groups_to_clip.append(list(h['pair'].parameters()))
        for block in groups_to_clip:nn.utils.clip_grad_norm_(block,1.,error_if_nonfinite=True)
        loss.append(v.detach())
    opt.step();return torch.stack(loss),report,stats,lr


def base_hash(h,digest):
    return digest({k:v for k,v in h.state_dict().items() if not k.startswith('pair.')})


def train(p,nets,root,identity,resume,smoke):
    from fate_oia.engine.ci26_base import OrderedImages,load,log,digest_state,atomic,object_sha256
    from fate_oia.engine.train_ci26 import shuffled,verify_space,check_batch_names
    opt=torch.optim.AdamW(nets.parameters(),lr=.00075,weight_decay=.03)
    start=0;path=root/'last.pth';totals={}
    if resume and path.exists():
        ck=load(path);start=ck['step'];check(ck['identity']==identity and 0<start<=TOTAL,'Wrong resume')
        nets.load_state_dict(ck['nets']);opt.load_state_dict(ck['opt'])
        totals={k:v.cuda() for k,v in ck['totals'].items()};del ck;log(root,'resume',step=start)
    gid=np.unique(p.groups,return_inverse=True)[1].reshape(-1)
    loader=OrderedImages(p.ds,p.cfg,30,1 if smoke else 4,SEED)
    if smoke:
        ids=shuffled(p.fit,SEED+2)[:30];b=next(iter(loader.order(ids)))
        v,d,_,_=step(p,nets,opt,b,gid[ids],390,True)
        check(torch.isfinite(v).all() and set(d)==set(nets),'Smoke')
        check(len({base_hash(nets[k],digest_state) for k in ['original','guard','guard_sham']})==1,'Protected parent changed')
        print('TRAIN_OK',identity,d,torch.cuda.max_memory_reserved()//2**20,flush=True);return
    for e in range(start//STEPS,4):
        order=shuffled(p.fit,SEED+e+1);names=[p.ds.samples[i].file_name for i in order]
        check(len(set(order))==len(order)==11646 and not set(names)&set(p.names),'Fit overlap')
        offset=max(0,start-e*STEPS);pos=offset*30;nets.train()
        for j,b in enumerate(loader.order(order[pos:]),offset):
            n=check_batch_names([b],names,pos);t=e*STEPS+j+1
            v,info,stats,lr=step(p,nets,opt,b,gid[order[pos:pos+n]],t,t in (390,584))
            for k,x in stats.items():
                if k not in totals:totals[k]=torch.zeros_like(x,dtype=torch.float64)
                totals[k]+=x.detach()
            if info:atomic(root/('gradients.json' if t==390 else 'alignment.json'),info)
            pos+=n
            if j==0 or t%100==0 or pos==len(order):
                values=v.tolist();check(np.isfinite(values).all() and (e or len(set(values))==1),'Loss drift')
                log(root,'update',epoch=e+1,step=t,n=pos,objective=values,lr=lr,peak_mib=torch.cuda.max_memory_reserved()//2**20)
            if t%100==0 or pos==len(order):
                verify_space(root,p.opt);atomic(path,dict(identity=identity,step=t,nets=nets.state_dict(),opt=opt.state_dict(),totals=totals))
        check(pos==len(order),'Partial epoch')
        log(root,'coverage',epoch=e+1,n=pos,step=t,order=object_sha256(order),totals={k:v.tolist() for k,v in totals.items()})
    ck=load(path);check(ck['step']==TOTAL and digest_state(ck['nets'])==digest_state(nets.state_dict()),'Checkpoint')
    nets.load_state_dict(ck['nets'])


@torch.no_grad()
def evaluate(p,nets,root,meta):
    from fate_oia.engine.ci26_base import OrderedImages,log,truth
    from fate_oia.engine.ci27_replay import atomic_npz
    from fate_oia.engine.train_ci26 import check_batch_names
    loader=OrderedImages(p.eval_ds,p.cfg,30,3,SEED+1);nets.eval();record={}
    def add(k,v):record.setdefault(k,[]).append(torch.stack(v.chunk(2),1).cpu().numpy())
    cal_names=[p.ds.samples[i].file_name for i in p.cal];pos=0;labels=[]
    for b in loader.order(p.cal):
        pos+=check_batch_names([b],cal_names,pos);labels.append(truth(b).bool().cpu().numpy())
        raw=encode(p,b['image'].cuda(non_blocking=True));h=nets['original']
        add('cal_views',diag.old.predict(p.mod,h,raw,'paired')[1]['z'])
    check(pos==1312 and not set(cal_names)&set(p.names),'Calibration overlap');log(root,'placebo',n=pos)
    pos=0
    for b in loader.order(p.outer):
        n=check_batch_names([b],p.names,pos);check(np.array_equal(truth(b).numpy(),p.y[pos:pos+n]),'Labels')
        raw=encode(p,b['image'].cuda(non_blocking=True))
        for k,h in nets.items():
            _,base,aux,_,_=diag.old.predict(p.mod,h,raw,'paired')
            if k=='original':add(k+'_views',base['z']);continue
            unit=h['pair'];keys=unit.project(*study.match(raw,h['field'].geo,k.endswith('sham')))
            terms,att=unit.read(keys,aux['c']);local=study.inject(p.mod,h,base,terms)
            check((att.gt(0).sum(2)==48).all() and torch.equal(local['z'][:,4:],base['z'][:,4:]),'Budget or raw reason')
            add(k+'_views',local['z']);add(k+'_terms',terms);add(k+'_energy',base['energy'])
            add(k+'_union',(att.gt(0).any(1).sum(1)*2).byte())
            for mode in study.MODES:
                t=terms
                if mode in ('static','no_condition','no_visual'):
                    t,other=unit.read(keys,aux['c'],mode)
                    if mode=='static':add(k+'_changed',(att.gt(0)&other.eq(0)).sum(2).byte())
                q=study.inject(p.mod,h,base,t,mode)
                check(torch.equal(local['z'][:,4:],q['z'][:,4:]),'Unexpected predicate path')
                if mode=='zero':check(torch.equal(q['z'],base['z']),'No-op replay')
                add(k+'_'+mode,q['z'][:,:4])
            del keys
        pos+=n;del raw
        if pos==n or pos%900==0 or pos==len(p.outer):log(root,'eval',n=pos)
    check(pos==3124,'Partial evaluation');out={k:np.concatenate(v) for k,v in record.items()}
    with np.load('../ci29_ci33fine01/pred.npz',allow_pickle=False) as prev:
        for i,k in enumerate(['paired_native','paired_flip']):np.testing.assert_array_equal(out['original_views'][:,i],prev[k])
    for k in ['guard','guard_sham']:
        np.testing.assert_array_equal(out[k+'_zero'],out['original_views'][:,:,:4])
        np.testing.assert_array_equal(out[k+'_views'][:,:,4:],out['original_views'][:,:,4:])
    scores={}
    for arm,h in nets.items():
        f=h['field'];w=(f.signs*nn.functional.softplus(f.factor)).cpu().numpy();out[arm+'_edges']=w
        spec=dict(prior=meta['prior'],groups=meta['groups'],mirror=.25,reflect=dec.PI.tolist(),tau=meta['tau'],edges=w.tolist())
        v=out[arm+'_views'];prob=dec.sigmoid(axis.read(v[:,0],v[:,1],spec));bits=prob>=p.tau
        scores[arm]=audit.evaluate(p.y.astype(bool),bits,prob,bits)['f1']
    return scores,atomic_npz(root/'pred.npz',names=np.asarray(p.names),y=p.y.astype(bool),tau=p.tau,
                             cal_names=np.asarray(cal_names),cal_y=np.concatenate(labels),**out)


def run(root,resume,smoke):
    from fate_oia.engine.ci26_base import log,atomic,digest_state,object_sha256
    from fate_oia.engine.train_ci26 import verify_space
    p=prepare('pilot');ref=diag.old.fresh(p)['paired'];nets=study.build(ref)
    check(not set(np.array(p.groups)[p.fit])&set(np.array(p.groups)[p.outer]),'Prefix overlap')
    labels=np.asarray([p.ds.samples[i].action+p.ds.samples[i].reason for i in p.fit],bool)
    initial={k:digest_state(v.state_dict()) for k,v in nets.items()}
    check(len(set(initial.values()))==2 and len({initial[k] for k in study.ARMS[1:]})==1 and
          len({base_hash(h,digest_state) for h in nets.values()})==1,'Initial drift')
    m=dict(plan=study.PLAN,seed=SEED,arms=list(nets),initial=initial,public=p.public,
           source={f.name:sha(f) for f in sorted(Path(__file__).parent.glob('*.py'))},
           split=[object_sha256(s) for s in (p.fit,p.cal,p.outer)],fit=len(p.fit),outer=len(p.outer),uses_test=False,
           feature_cache=False,task_init='fresh',tau=p.tau.tolist(),prior=ref['field'].prior.tolist(),groups=grammar(labels)[:2])
    m['parameters']={k:sum(x.numel() for x in v.parameters()) for k,v in nets.items()}
    m['identity']=object_sha256(m)
    if smoke:return train(p,nets,root,m['identity'],False,True)
    if resume:check(read(root/'manifest.json')==m,'Resume mismatch')
    else:atomic(root/'manifest.json',m)
    log(root,'init',identity=m['identity'],free_mib=verify_space(root,p.opt))
    train(p,nets,root,m['identity'],resume,False);trained={k:digest_state(v.state_dict()) for k,v in nets.items()}
    parent={k:base_hash(h,digest_state) for k,h in nets.items()}
    check(trained['original']==parent['guard']==parent['guard_sham']==PARENT,'Original training drift')
    scores,digest=evaluate(p,nets,root,m)
    check(all(trained[k]==digest_state(v.state_dict()) for k,v in nets.items()) and digest_state(p.backbone.state_dict())==p.public,'Drift')
    atomic(root/'COMPLETE.json',dict(identity=m['identity'],n=3124,steps=TOTAL,exact=True,scores=scores,trained=trained,parent=parent,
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
