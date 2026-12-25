"""Reproduce a saved local readout step for step while training new policies in isolation."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn


SEED=282113
PARENT='4b49591e53bc7013830e273217ebc5fe8f175bee4bae1f195f36a6aaa82bcbfa'


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def module(p,k):
    spec=importlib.util.spec_from_file_location(k,p)
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def step(mods,nets,opt,raw,y,groups,t):
    d,ex,ref,trunk,b,policy=mods
    with torch.no_grad():
        x=nets['field'](raw)
    rate,info=trunk.step(d,ex,{'field':nets['field']},opt[0],{'field':raw},y,t)
    diag={'field':info['field']}
    if t<=389:
        return rate,diag
    x['ris_graph']=policy.graph(raw)
    opt[1].zero_grad(set_to_none=True)
    opt[1].param_groups[0]['lr']=rate
    for key,head in nets['arms'].items():
        if key=='fixed':
            g,v=head(raw,x['z'],'fixed')
            z=head.predict(d,x,g,v,'fixed')
            loss=d.losses(z,y,head.prior)[0].mean()+.2*ex.ranking(z['z'],y,focus=x['z'])
            trend=torch.stack([g.sum(-1).mean(),(g>0).float().sum(-1).mean()])
        else:
            loss,trend=policy.loss(mods,key,head,raw,x,y,groups,t)
        loss.backward()
        norms=[nn.utils.clip_grad_norm_(p.parameters(),1.,error_if_nonfinite=True) for p in (head.a,head.r)]
        diag[key]=torch.cat([torch.stack([loss.detach(),*norms]),trend.detach()])
    opt[1].step()
    return rate,diag


@torch.no_grad()
def evaluate(root,tag,mods,nets,backbone,ds,idx,groups,loader,parent):
    from fate_oia.engine.ci26_base import log,truth
    from fate_oia.engine.ci27_replay import atomic_npz
    from fate_oia.engine.train_ci26 import check_batch_names
    d,_,ref,_,_,policy=mods
    names=[ds.samples[i].file_name for i in idx]
    pos,rows=0,{}
    nets.eval()
    for batch in loader.order(idx):
        n=check_batch_names([batch],names,pos)
        raw=backbone(batch['image'].cuda(non_blocking=True),ref)['reg12']
        group=torch.as_tensor(groups[idx[pos:pos+n]],device='cuda')
        x=nets['field'](raw)
        fixed=nets['arms']['fixed']
        g,v=fixed(raw,x['z'],'fixed')
        out=policy.views(mods,nets['arms'],raw,x,group,SEED+991+pos)
        out.update(global_z=x['z'],fixed=fixed.predict(d,x,g,v,'fixed')['z'],y=truth(batch).bool())
        for k,q in out.items():
            rows.setdefault(k,[]).append(q.cpu().numpy())
        pos+=n
        if pos%900==0 or pos==len(idx):
            log(root,'eval',tag=tag,n=pos)
        del raw,out
    arr={k:np.concatenate(v) for k,v in rows.items()}
    arr.update(idx=np.array(idx),group=groups[idx],names=np.array(names))
    with np.load(parent/(tag+'.npz'),allow_pickle=False) as prior:
        require(pos==len(idx) and all(np.array_equal(arr[k],prior[k]) for k in
                ('idx','names','group','y','global_z','fixed')),'Original head did not replay '+tag)
    require(all(len(q)==pos and np.isfinite(q).all() for k,q in arr.items() if k!='names'),'Missing predictions')
    log(root,'paired',tag=tag,n=pos,exact=True)
    return atomic_npz(root/(tag+'.npz'),**arr)


def run(root,paths,resume):
    from fate_oia.engine.ci26_base import OrderedImages,atomic,digest_state,file_sha256,load,log,object_sha256,truth
    from fate_oia.engine.train_ci26 import shuffled,check_batch_names,verify_space
    code={k:file_sha256(v) for k,v in paths.items()}
    b=module(paths.pop('bass'),'bass')
    policy=module(paths.pop('policy'),'policy')
    policy.graph=module(paths.pop('graph'),'graph').graph
    helper=module(paths.pop('scout'),'scout')
    st=module(paths.pop('saturation'),'stable')
    paths.pop('full')
    parent=Path('../ci28_bass01')
    pm,pe=[b.read(parent/k) for k in ('manifest.json','COMPLETE.json')]
    require(pm['identity']==pe['identity']==PARENT==object_sha256({k:v for k,v in pm.items() if k!='identity'}) and
            not pm['test'] and not pe['test'] and pe['steps']==1556 and
            all(file_sha256(parent/(k+'.npz'))==v for k,v in pe['files'].items()) and
            {k:v for k,v in code.items() if k not in ('policy','graph')}==dict(pm['modules'],bass=pm['script']),
            'Parent or dependencies')
    pre=Path('../ci28_graph01')
    check,complete=[b.read(pre/k) for k in ('manifest.json','COMPLETE.json')]
    require(check['identity']==complete['identity'] and check['parent']==PARENT and check['script']==code['graph'] and
            complete['exact'] and not complete['test'] and file_sha256(pre/'cal.npz')==complete['files']['cal'],
            'Missing calibration check')
    with np.load(pre/'cal.npz',allow_pickle=False) as stats:
        rho=stats['original'].mean(0,dtype=float)
        require(bool(min(rho[:4].mean(),rho[2:4].mean())>=.1)==policy.DESIGN['graph_enabled'],'Wrong policy for calibration')
    _,tm,_,_,parts,cfg,opt,ds,backbone,initial,groups,fit,cal,outer=helper.context(paths)
    d,ex,ref,trunk=parts
    mods=(*parts,b,policy)
    spec=b.read(Path('../ci28_exchange01/manifest.json'))
    old,_=b.build(d,ex,ref,st,spec,'cuda')
    arms=policy.build(old['fixed'])
    nets=nn.ModuleDict(dict(field=old['old']['field'],arms=arms)).cuda()
    del old,initial
    require(digest_state(nets['field'].state_dict())==pm['initial'] and
            digest_state(arms['fixed'].state_dict())==pm['initial_local'],'Global or control initialization drift')
    optim=[torch.optim.AdamW(x.parameters(),lr=.00075,weight_decay=.03) for x in (nets['field'],arms)]
    m=dict(script=file_sha256(Path(__file__)),modules=code,scan=tm['scan'],source=tm['source'],split=tm['split'],
           parent=PARENT,backbone=tm['backbone'],weight_sha=tm['weight_sha'],test=False,feature_cache=False,
           seed=SEED,batch=30,epochs=4,steps=389,fit=len(fit),cal=len(cal),outer=len(outer),design=policy.DESIGN,
           initial={k:digest_state(net.state_dict()) for k,net in arms.items()},
           params={k:sum(p.numel() for p in net.parameters()) for k,net in arms.items()})
    m['identity']=object_sha256(m)
    refs={r['epoch']:r for r in (json.loads(q) for q in (parent/'events.jsonl').read_bytes().splitlines())
          if r['event']=='coverage'}
    loader=OrderedImages(ds,cfg,30,4,SEED)
    verify_space(root,opt)
    last=root/'last.pth'
    start=0
    if resume:
        require(b.read(root/'manifest.json')==m and not (root/'COMPLETE.json').exists(),'Invalid resume')
        if last.exists():
            ck=load(last)
            require(ck['identity']==m['identity'] and 0<ck['step']<=1556 and len(ck['optim'])==2,'Bad checkpoint')
            start=ck['step']
            nets.load_state_dict(ck['nets'])
            for x,state in zip(optim,ck['optim']):
                x.load_state_dict(state)
            del ck
        log(root,'resume',step=start)
    else:
        atomic(root/'manifest.json',m)
        log(root,'init',identity=m['identity'],params=m['params'])
    for ep in range(start//389,4):
        order=shuffled(fit,SEED+ep+1)
        names=[ds.samples[i].file_name for i in order]
        pos=max(0,(start-ep*389)*30)
        nets.train()
        for j,batch in enumerate(loader.order(order[pos:]),pos//30):
            t=ep*389+j+1
            n=check_batch_names([batch],names,pos)
            raw=backbone(batch['image'].cuda(non_blocking=True),ref)['reg12']
            group=torch.as_tensor(groups[order[pos:pos+n]],device='cuda')
            rate,diag=step(mods,nets,optim,raw,truth(batch).cuda(),group,t)
            pos+=n
            if j%60==0 or pos==len(order):
                require(all(torch.isfinite(v).all() for v in diag.values()),'Nonfinite diagnostics')
                log(root,'update',epoch=ep+1,step=t,n=pos,lr=rate,diag={k:v.tolist() for k,v in diag.items()},
                    peak_mib=torch.cuda.max_memory_reserved()//2**20)
            del raw
            if pos==len(order):
                state={k:digest_state(h.state_dict()) for k,h in arms.items()}
                field=digest_state(nets['field'].state_dict())
                baseline=refs[ep+1]
                require(field==baseline['field'] and state['fixed']==baseline['weights']['fixed'] and
                        object_sha256(order)==baseline['order'] and pos==11646,'Paired training diverged')
                params={k:torch.cat((h.a.competition,h.r.competition),1).detach().squeeze(-1).tolist()
                        for k,h in arms.items() if hasattr(h.a,'competition')}
                log(root,'coverage',n=pos,epoch=ep+1,step=t,order=baseline['order'],field=field,weights=state,
                    competition=params)
            if t in (1,390) or j%100==99 or pos==len(order):
                verify_space(root,opt)
                atomic(last,dict(identity=m['identity'],nets=nets.state_dict(),step=t,optim=[o.state_dict() for o in optim]))
        require(pos==11646,'Missed training samples')
    weights=digest_state(nets.state_dict())
    ck=load(last)
    require(ck['identity']==m['identity'] and ck['step']==1556 and digest_state(ck['nets'])==weights,'Bad final weights')
    nets.load_state_dict(ck['nets'])
    del ck
    files={k:evaluate(root,k,mods,nets,backbone,ds,idx,groups,loader,parent) for k,idx in
           [('cal',cal),('seen',shuffled(fit,SEED+101)[:len(cal)]),('outer',outer)]}
    require(digest_state(nets.state_dict())==weights and digest_state(backbone.state_dict())==tm['backbone'],'Weights changed')
    atomic(root/'COMPLETE.json',dict(identity=m['identity'],files=files,test=False,steps=1556,exact=True,
                                     n=len(outer),weights=weights,checkpoint=file_sha256(last)))
    log(root,'complete',n=len(outer),steps=1556,weights=weights)


if __name__=='__main__':
    import msvcrt
    parser=argparse.ArgumentParser()
    for k in ('root','source','exchange','addon','trunk','scout','saturation','full','bass','policy','graph'):
        parser.add_argument('--'+k,type=Path,required=True)
    parser.add_argument('--resume',action='store_true')
    args=vars(parser.parse_args())
    root,resume=args.pop('root'),args.pop('resume')
    root.mkdir(exist_ok=resume)
    with (root/'lock').open('a+b') as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            run(root,args,resume)
        except Exception as exc:
            from fate_oia.engine.ci26_base import log
            log(root,'failed',error=type(exc).__name__,message=str(exc)[:550])
            raise
