"""Matched RGB-only four-epoch JEC runs. No implicit changes to the archived parent."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import ci33_jec as study
import ci33_mjs_trial as runner
from ci29_parent import SEED, prepare, read, sha, check
from ci33_moments import grammar


@torch.no_grad()
def parity(p,h,s,raw,k):
    old=study.old.predict(p.mod,h,raw,'paired')[1]
    current,aux=study.read(p.mod,h,s,k)
    check(torch.equal(old['energy'],aux['unary']) and torch.equal(old['z'][:,4:],current['z'][:,4:]),'Unary drift')
    if k in ('original','project'):
        check(torch.equal(old['z'],current['z']),'Parent forward mismatch')
    elif not bool(h['detail'].pair_w.any()):
        check(torch.equal(old['z'],current['z']),'Nonzero initial change')


def smoke_test(p,nets,identity):
    from fate_oia.engine.ci26_base import OrderedImages,digest_state
    from fate_oia.engine.train_ci26 import shuffled
    opt=torch.optim.AdamW(nets.parameters(),lr=.00075,weight_decay=.03)
    ids=shuffled(p.fit,SEED+2)[:30]
    b=next(iter(OrderedImages(p.ds,p.cfg,30,1,SEED).order(ids)))
    g=np.unique(p.groups,return_inverse=True)[1].reshape(-1)[ids]
    for t in (1,390,391):
        loss,info,rows,_=runner.step(p,nets,opt,b,g,t,True)
        check(torch.isfinite(loss).all() and set(info)==set(nets),'Missing arm')
        if t==1:
            check(len(set(loss.tolist()))==1,'Warmup mismatch')
        else:
            check(all(x.numel()==32 for x in rows.values()),'Ledger shape')
            check(all(info[k]['pair_grad']>0 for k in study.ARMS[1:] if k!='project'),'Dead coupling')
            check(info['select']['fraction']==info['permuted']['fraction'],'Different quotas')
        with torch.no_grad():
            raw=runner.encode(p,b['image'].cuda(non_blocking=True))
            for k,h in nets.items():
                parity(p,h,study.routing.extract(p.mod,h,raw,False),raw,k)
    # Projection can be inactive on a minibatch, so validate live paths rather than force a difference.
    check(len({digest_state(h.state_dict()) for h in nets.values()})>=5,'Updates collapsed')
    print('TRAIN_OK',identity,info,torch.cuda.max_memory_reserved()//2**20,flush=True)


@torch.no_grad()
def evaluate(p,nets,root,m):
    from fate_oia.engine.ci26_base import OrderedImages,log,truth
    from fate_oia.engine.ci27_replay import atomic_npz
    from fate_oia.engine.train_ci26 import check_batch_names
    loader=OrderedImages(p.eval_ds,p.cfg,30,3,SEED+1);nets.eval();record={}
    def add(k,v):record.setdefault(k,[]).append(torch.stack(v.chunk(2),1).cpu().numpy())
    cal=[p.ds.samples[i].file_name for i in p.cal]; pos=0; labels=[]
    for b in loader.order(p.cal):
        pos+=check_batch_names([b],cal,pos);labels.append(truth(b).bool().cpu().numpy())
        raw=runner.encode(p,b['image'].cuda(non_blocking=True))
        for k,h in nets.items():
            s=study.routing.extract(p.mod,h,raw,False)
            loc,aux=study.read(p.mod,h,s,k)
            add(k+'_cal_j',aux['j']);add(k+'_cal_views',loc['z'])
    check(pos==1312 and not set(cal)&set(p.names),'Calibration mismatch'); log(root,'placebo',n=pos)
    means={k:torch.from_numpy(np.concatenate(record[k+'_cal_j']).mean(0,dtype=float)).float().cuda() for k in nets}
    pos=0
    for b in loader.order(p.outer):
        n=check_batch_names([b],p.names,pos);check(np.array_equal(truth(b).numpy(),p.y[pos:pos+n]),'Label mismatch')
        raw=runner.encode(p,b['image'].cuda(non_blocking=True))
        for k,h in nets.items():
            f=h['field'];s=study.routing.extract(p.mod,h,raw,False)
            if not pos:parity(p,h,s,raw,k)
            loc,aux=study.read(p.mod,h,s,k)
            check((aux['aa'].gt(0).sum(-1)==96).all() and (s['ar'].gt(0).sum(-1)==48).all(),'Budget')
            add(k+'_views',loc['z']);add(k+'_field',s['field']['z']);add(k+'_j',aux['j']);add(k+'_unary',aux['unary'])
            mean=means[k].repeat_interleave(n,dim=0)
            for name,en in [('off',aux['unary']),('mean',aux['unary']+mean@study.basis(f.states,f.prior).T)]:
                add(k+'_'+name,p.mod.addon.marginal(en,f.states))
            if k in ('original','joint','select','sham','permuted'):
                for mode in ('static','misroute','no_cond','no_visual'):
                    change,ctl=study.read(p.mod,h,s,k,mode)
                    check(torch.equal(change['z'][:,4:],loc['z'][:,4:]),'Predicate intervention')
                    add(k+'_'+mode,change['z'][:,:4])
                    if mode=='static':add(k+'_changed',(aux['aa'].gt(0)&ctl['aa'].eq(0)).sum(-1).byte())
        pos+=n
        if pos==n or pos%900==0 or pos==len(p.outer):log(root,'eval',n=pos)
    check(pos==3124,'Coverage'); out={k:np.concatenate(v) for k,v in record.items()}
    with np.load('../ci29_ci33fine01/pred.npz',allow_pickle=False) as parent:
        for i,key in enumerate(('paired_native','paired_flip')):np.testing.assert_array_equal(out['original_views'][:,i],parent[key])
    scores={}
    for k,h in nets.items():
        f=h['field']; w=(f.signs*F.softplus(f.factor)).cpu().numpy();out[k+'_edges']=w
        spec=dict(prior=m['prior'],groups=m['groups'],mirror=.25,reflect=runner.dec.PI.tolist(),tau=m['tau'],edges=w.tolist())
        v=out[k+'_views'];prob=runner.dec.sigmoid(runner.axis.read(v[:,0],v[:,1],spec));bits=prob>=p.tau
        scores[k]=runner.audit.evaluate(p.y.astype(bool),bits,prob,bits)['f1']
    digest=atomic_npz(root/'pred.npz',names=np.asarray(p.names),y=p.y.astype(bool),tau=p.tau,
                      cal_names=np.asarray(cal),cal_y=np.concatenate(labels),states=f.states.cpu().numpy(),**out)
    return scores,digest


def run(root,resume,smoke):
    from fate_oia.engine.ci26_base import log,atomic,digest_state,object_sha256
    from fate_oia.engine.train_ci26 import verify_space
    p=prepare('pilot'); ref=study.old.fresh(p)['paired']; nets=study.build(ref)
    split=[p.fit,p.cal,p.outer];g=[set(np.asarray(p.groups)[s]) for s in split]
    check([len(s) for s in split]==[11646,1312,3124] and not (g[0]&g[1] or g[1]&g[2] or g[2]&g[0]),'Splits')
    labels=np.asarray([p.ds.samples[i].action+p.ds.samples[i].reason for i in p.fit],bool)
    initial={k:digest_state({key:v for key,v in h.state_dict().items() if key!='detail.pair_w'}) for k,h in nets.items()}
    check(len(set(initial.values()))==1,'Initial mismatch')
    m=dict(plan=study.PLAN,seed=SEED,arms=list(nets),initial=initial,public=p.public,
           source={f.name:sha(f) for f in sorted(Path(__file__).parent.glob('*.py'))},
           split=[object_sha256(s) for s in split],fit=len(p.fit),outer=len(p.outer),uses_test=False,
           feature_cache=False,task_init='fresh',tau=p.tau.tolist(),prior=ref['field'].prior.tolist(),groups=grammar(labels)[:2],
           parameters={k:sum(v.numel() for v in h.parameters()) for k,h in nets.items()})
    m['identity']=object_sha256(m); previous=runner.study
    try:
        runner.study=study
        if smoke:return smoke_test(p,nets,m['identity'])
        if resume:check(read(root/'manifest.json')==m,'Resume mismatch')
        else:atomic(root/'manifest.json',m)
        log(root,'init',identity=m['identity'],free_mib=verify_space(root,p.opt))
        runner.train(p,nets,root,m['identity'],resume,False)
    finally:runner.study=previous
    trained={k:digest_state(v.state_dict()) for k,v in nets.items()}
    check(trained['original']==runner.PARENT,'Training drift')
    scores,digest=evaluate(p,nets,root,m)
    check(all(trained[k]==digest_state(v.state_dict()) for k,v in nets.items()) and digest_state(p.backbone.state_dict())==p.public,'Drift')
    atomic(root/'COMPLETE.json',dict(identity=m['identity'],n=3124,steps=runner.TOTAL,exact=True,scores=scores,trained=trained,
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
