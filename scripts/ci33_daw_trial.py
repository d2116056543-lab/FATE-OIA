"""Matched training and signed-mass evaluation. Each score uses one head only."""
import argparse
import copy
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import ci33_daw as study
import ci33_risk_trial as tr
from ci33_cfs_trial import single,parent
from ci29_parent import check,prepare,SEED,sha,read
from fate_oia.engine.ci26_base import OrderedImages,atomic,digest_state,log,object_sha256,truth
from fate_oia.engine.ci27_replay import atomic_npz
from fate_oia.engine.train_ci26 import check_batch_names,verify_space,shuffled


@torch.no_grad()
def observe(p,h,raw,pars):
    record=tr.observe(p,h,raw,pars,True);s=study.routing.extract(p.mod,h,raw,False);m=h['detail']
    loc,aux,_,_=study.routing.read(p.mod,h,s,s['live'])
    stat,addr=study.queries(m,s,False);ds,att=study.route(m,s,stat);da,aa=study.route(m,s,addr)
    check(torch.equal(stat,s['static']) and torch.equal(aa,aux['aa']),'Selection drift')
    single_cf=single(p.mod.addon.marginal,h['field'].states,loc['energy'],ds-da)
    torch.testing.assert_close(single_cf,loc['z'][:,:4]+(ds-da),atol=1.e-5,rtol=0)
    def pair(x):return torch.stack(x.chunk(2),1).cpu().numpy()
    np.testing.assert_array_equal(record['changed'],pair((aa.gt(0)&att.eq(0)).sum(-1).byte()))
    record.update(single=pair(single_cf),shift=pair(ds-da))
    return record


@torch.no_grad()
def evaluate(p,nets,root,m,pars):
    nets.eval();out={};scores={};loader=OrderedImages(p.ds,p.cfg,30,3,SEED+1)
    for k,h in nets.items():
        f=h['field'];out[k+'_edges']=(f.signs*F.softplus(f.factor)).cpu().numpy()
    ref=root.parent/'ci29_ci33risk01/pred.npz';check(sha(ref)==parent.PRED,'Parent')
    with np.load(ref,allow_pickle=False) as a:
        for part,ids in [('outer',p.outer),('cal',p.cal)]:
            key=part+'_';names=[p.ds.samples[i].file_name for i in ids];labels=a[key+'y']
            np.testing.assert_array_equal(names,a[key+'names']);rows={};scores[part]={};pos=0
            for batch in loader.order(ids):
                n=check_batch_names([batch],names,pos);np.testing.assert_array_equal(truth(batch).numpy(),labels[pos:pos+n])
                raw=tr.run4.encode(p,batch['image'].cuda(non_blocking=True))
                for k,h in nets.items():
                    if not pos:tr.run4.exact_path(p,h,raw)
                    for j,t in observe(p,h,raw,pars).items():rows.setdefault(key+k+'_'+j,[]).append(t)
                pos+=n
                if pos==30 or pos%900==0 or pos==len(ids):log(root,part,n=pos)
            check(pos==len(ids),'Partial evaluation');out.update({j:np.concatenate(t) for j,t in rows.items()})
            out[key+'names']=np.asarray(names);out[key+'y']=labels
            for j in ['views','delta','static','field','changed','moments','wrong']:
                idx=key+'original_'+j;np.testing.assert_array_equal(out[idx],a[idx])
            for k in nets:
                spec=dict(prior=m['prior'],groups=m['groups'],mirror=.25,reflect=tr.run4.dec.PI.tolist(),tau=m['tau'],edges=out[k+'_edges'].tolist())
                z=tr.replay(out[key+k+'_views'],out[key+k+'_delta'],spec)
                prob=tr.run4.dec.sigmoid(z);bits=prob>=p.tau
                scores[part][k]=tr.run4.audit.evaluate(labels,bits,prob,bits)['f1']
            log(root,'measured',part=part,scores=scores[part])
    return scores,atomic_npz(root/'pred.npz',**out)


def run(root,resume,smoke):
    p=prepare('pilot');ref=study.old.fresh(p)['paired'];nets=nn.ModuleDict({k:copy.deepcopy(ref) for k in study.ARMS})
    parts=[p.fit,p.cal,p.outer];groups=np.asarray(p.groups);src=root.parent/'ci29_ci33risk01'
    refmeta=read(src/'manifest.json');check(refmeta['identity']==parent.PARENT and sha(src/'pred.npz')==parent.PRED,'Reference')
    check([len(q) for q in parts]==[11646,1312,3124] and not any(set(groups[x])&set(groups[y]) for i,x in enumerate(parts) for y in parts[:i]),'Split')
    decoder=root.parent/'ci29_ci33bpe01/COMPLETE.json';check(sha(decoder)==tr.RECEIPT,'Calibration')
    par=read(decoder)['params']['bipolar'];pars=[torch.as_tensor(np.asarray(par[k])[13:,1::2],device='cuda') for k in ('mean','coef')]
    init={k:digest_state(h.state_dict()) for k,h in nets.items()}
    check(set(init.values())=={refmeta['initial']['original']},'Initialization')
    p.daw_cut=torch.as_tensor(tr.run4.dec.logit(p.tau)[:4],device='cuda',dtype=torch.float32)
    m=dict(plan=study.PLAN,arms=list(nets),seed=SEED,initial=init,public=p.public,calibration=tr.RECEIPT,pars=par,
           source={f.name:sha(f) for f in sorted(Path(__file__).parent.glob('*.py'))},split=[object_sha256(q) for q in parts],
           fit=len(p.fit),outer=len(p.outer),uses_test=False,feature_cache=False,task_init='fresh',tau=p.tau.tolist(),
           prior=ref['field'].prior.tolist(),groups=refmeta['groups'],parameters={k:sum(t.numel() for t in h.parameters()) for k,h in nets.items()})
    check(all(m[k]==refmeta[k] for k in ('seed','split','public','prior','tau','pars')),'Control drift')
    m['identity']=object_sha256(m);prev=tr.run4.study
    try:
        tr.run4.study=study
        if smoke:
            opt=torch.optim.AdamW(nets.parameters(),lr=.00075,weight_decay=.03)
            ids=shuffled(p.fit,SEED+2)[:30];batch=next(iter(OrderedImages(p.ds,p.cfg,30,1,SEED).order(ids)))
            g=np.unique(groups,return_inverse=True)[1].reshape(-1)[ids]
            for t in (1,390):
                val,d,_,_=tr.run4.step(p,nets,opt,batch,g,t,True)
                check(torch.isfinite(val).all() and set(d)==set(nets) and (t!=1 or len(set(val.tolist()))==1),'Training smoke')
            check(len({digest_state(h.state_dict()) for h in nets.values()})==len(nets),'Identical updates')
            raw=tr.run4.encode(p,batch['image'].cuda());h=nets['daw'];tr.run4.exact_path(p,h,raw);obs=observe(p,h,raw,pars)
            check(np.isfinite(obs['single']).all(),'Readout smoke');print('TRAIN_OK',m['identity'],d['daw'],flush=True);return
        if resume:check(read(root/'manifest.json')==m,'Resume mismatch')
        else:atomic(root/'manifest.json',m)
        log(root,'init',identity=m['identity'],free_mib=verify_space(root,p.opt))
        tr.run4.train(p,nets,root,m['identity'],resume,False)
    finally:tr.run4.study=prev
    trained={k:digest_state(h.state_dict()) for k,h in nets.items()}
    check(trained['original']==tr.run4.PARENT and len(set(trained.values()))==len(nets),'Parent drift or inactive arm')
    log(root,'reference',parent=trained['original']);scores,digest=evaluate(p,nets,root,m,pars)
    check(all(trained[k]==digest_state(h.state_dict()) for k,h in nets.items()) and digest_state(p.backbone.state_dict())==p.public,'Drift')
    atomic(root/'COMPLETE.json',dict(identity=m['identity'],n=3124,cal=1312,steps=tr.run4.TOTAL,exact=True,scores=scores,
           trained=trained,checkpoint=sha(root/'last.pth'),files={'pred.npz':digest,'gradients.json':sha(root/'gradients.json'),
                                                              'alignment.json':sha(root/'alignment.json')}))
    log(root,'complete',scores=scores,digest=digest)


if __name__=='__main__':
    import msvcrt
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
