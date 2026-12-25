"""One RGB model. Distributed action evidence and signed sparse explanation witnesses."""
import argparse
import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn


SEED, BATCH, STEPS = 282113, 30, 537
CONTROL = '167772d2e1b6a50f2e601ceeadd940ab85158f468425c7a70e6ea6080900e733'
SCREEN = '4b49591e53bc7013830e273217ebc5fe8f175bee4bae1f195f36a6aaa82bcbfa'
VIEWS = ('z','global_z','static','misplaced','no_reason_query')


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def build(field,bass):
    # Both task-specific paths are initialized now, not taken from fitted screens.
    local=bass.SignedField(field).to(field.prior.device)
    for track in (local.a,local.r):
        track.threshold.requires_grad_(False)
        track.slope.requires_grad_(False)
    return nn.ModuleDict(dict(field=field,local=local))


def propose(h,raw,z):
    ha=h.a(raw,h.geo,z,None,'dense')
    hr=h.r(raw,h.geo,z,None,'fixed')
    return tuple(torch.cat(pair,1) for pair in zip(ha,hr))


def update(d,h,x,g,v):
    a=h.a.aggregate(g[:,:4],v[:,:4],'dense')
    r=h.r.aggregate(g[:,4:],v[:,4:],'fixed')
    energy=x['energy'].detach()+a@h.states.T
    return dict(energy=energy,z=torch.cat((d.marginal(energy,h.states),x['z'][:,4:].detach()+r),1))


def step(mods,net,optimizer,raw,y,t):
    full,d,ex=mods[:3]
    field,h=net['field'],net['local']
    lr=full.learning_rate(t,STEPS)
    optimizer.param_groups[0]['lr']=lr
    optimizer.zero_grad(set_to_none=True)
    global_out=field(raw)
    x={k:v.detach() for k,v in global_out.items()}
    main=d.losses(global_out,y,h.prior)[0].mean()+.2*ex.ranking(global_out['z'],y)
    main.backward()
    reason=[*field.r.parameters(),field.bias]
    skip={id(p) for p in reason}
    branches=[[p for p in field.parameters() if id(p) not in skip],reason]
    losses=[main.detach()]
    if t>STEPS:
        g,v=propose(h,raw,x['z'])
        out=update(d,h,x,g,v)
        loss=d.losses(out,y,h.prior)[0].mean()+.2*ex.ranking(out['z'],y,focus=x['z'])
        if t==STEPS+1:
            with torch.no_grad():
                for mode,sl in [('dense',slice(4)),('fixed',slice(4,25))]:
                    gate,value=h(raw,x['z'],mode)
                    ref=h.predict(d,x,gate,value,mode)['z']
                    require(torch.equal(ref[:,sl],out['z'][:,sl]),'Task readout mismatch')
            grads=torch.autograd.grad(loss,[h.a.key.weight,h.r.key.weight,h.a.query.weight,h.r.query.weight],
                                      retain_graph=True)
            require(all(q.norm()>0 for q in grads),'Missing dynamic query or key gradient')
        loss.backward()
        branches.extend([list(h.a.parameters()),list(h.r.parameters())])
        losses.append(loss.detach())
    norms=[nn.utils.clip_grad_norm_(ps,1.,error_if_nonfinite=True) for ps in branches]
    optimizer.step()
    return lr,torch.stack(losses+norms)


@torch.no_grad()
def views(mods,net,raw,seed,active=True):
    _,d,_,_,bass=mods
    h=net['local']
    x=net['field'](raw)
    z=x['z']
    if not active:
        return {k:z for k in VIEWS}
    g,v=propose(h,raw,z)
    prior=h.prior.logit().expand_as(z)
    static=propose(h,raw,prior)[0]
    masked=propose(h,raw,torch.cat((z[:,:4],prior[:,4:]),1))[0]
    wrong=bass.permute(g,seed)
    require(torch.equal(wrong.sort(-1).values,g.sort(-1).values) and ((g[:,4:]>0).sum(-1)==16).all()
            and torch.allclose(g[:,:4].sum(-1),torch.full_like(z[:,:4],16.),rtol=0.,atol=1.e-5),
            'Mass or permutation mismatch')
    out={k:update(d,h,x,a,v)['z'] for k,a in [('z',g),('static',static),('no_reason_query',masked),('misplaced',wrong)]}
    ids=g.topk(16,-1).indices
    overlap=(static.topk(16,-1).indices[:,:,:,None]==ids[:,:,None,:]).any(3).sum(2)
    out.update(global_z=z,ids=ids.byte(),overlap=overlap.byte(),mass=g.sum(2),ess=g.sum(2).square()/g.square().sum(2))
    return out


@torch.no_grad()
def evaluate(root,m,mods,net,backbone,test,loader,driver,ep,replay=False):
    from fate_oia.engine.ci26_base import truth,log,digest_state
    from fate_oia.engine.train_ci26 import check_batch_names
    from fate_oia.engine.ci26_deploy import metrics
    full,_,_,ref,_=mods
    net.eval()
    names=[s.file_name for s in test.samples]
    pos,rows=0,{}
    for batch in loader.order(list(range(len(test)))):
        n=check_batch_names([batch],names,pos)
        rgb=batch['image'].cuda(non_blocking=True)
        out=views(mods,net,driver.encode(backbone,rgb,ref),SEED+pos,ep>1)
        flip=views(mods,net,driver.encode(backbone,rgb.flip(-1),ref),SEED+pos+5000,ep>1)
        out.update({'flip_'+k:flip[k][:,:4] for k in VIEWS})
        out['y']=truth(batch).bool()
        for k,v in out.items():
            rows.setdefault(k,[]).append(v.cpu().numpy())
        pos+=n
        if pos%1500==0 or pos==4572:
            log(root,'eval',n=pos,epoch=ep,replay=replay)
    a={k:np.concatenate(v) for k,v in rows.items()}
    require(pos==4572 and all(len(v)==pos and np.isfinite(v).all() for v in a.values()),'Missing or nonfinite')
    with np.load('../ci28_stage02/stage.npz',allow_pickle=False) as original:
        require(names==original['names'].tolist() and np.array_equal(a['y'],original['y']),'Test order or labels')
    a.update(names=np.array(names),p=full.probabilities(a['z'],a['flip_z']),tau=np.array(m['tau']))
    q=metrics(a['y'],a['p']>=a['tau'])
    log(root,'test_scores',epoch=ep,n=pos,replay=replay,arm='splitread',weights=digest_state(net.state_dict()),
        scores=[q[k] for k in full.METRICS])
    return q,a


def run(root,paths,resume):
    from fate_oia.engine.ci26_base import OrderedImages,atomic,digest_state,file_sha256,load,log,object_sha256,truth
    from fate_oia.engine.ci27_replay import atomic_npz
    from fate_oia.engine.train_ci26 import check_batch_names,shuffled,verify_space
    hashes={k:file_sha256(v) for k,v in paths.items()}
    driver=module(paths.pop('driver'),'regfull')
    bass=module(paths.pop('bass'),'bass')
    old=Path('../ci28_regfull01')
    base,end=[driver.read(old/k) for k in ('manifest.json','COMPLETE.json')]
    pilot=Path('../ci28_bass01')
    pm,pe=[driver.read(pilot/k) for k in ('manifest.json','COMPLETE.json')]
    require(base['identity']==end['identity']==CONTROL and pm['identity']==pe['identity']==SCREEN and
            all(p['identity']==object_sha256({k:v for k,v in p.items() if k!='identity'}) for p in (base,pm))
            and end['exact'] and end['steps']==6444 and not pe['test'] and pe['steps']==1556 and
            all(file_sha256(pilot/(k+'.npz'))==v for k,v in pe['files'].items()) and
            hashes==dict(base['modules'],driver=base['script'],bass=pm['script']),'Parent identity')
    # Reconstruct only the original initialization. Never load any prior task checkpoint.
    sub=root/'reference_config'
    sub.mkdir(exist_ok=True)
    cfg,opt,ds,test,_,backbone,initial,ref_m,parts=driver.setup(sub,paths,(sub/'manifest.json').exists())
    require(ref_m==base,'Protocol differs from the previous full run')
    net=build(initial['contrast']['field'],bass)
    del initial
    mods=(*parts,bass)
    full,d,ex,ref=parts
    design=dict(base['design'],reader='scene-conditioned dense actions, signed top-16 reasons; global-only epoch 1',
                analysis=list(VIEWS),rank=.2,local_lr_ratio=1.,protocol='development test, not a blind benchmark')
    m=dict(base,modules=hashes,script=file_sha256(Path(__file__)),design=design,initial=digest_state(net.state_dict()),
           reference=CONTROL,screen=SCREEN,params=sum(p.numel() for p in net.parameters() if p.requires_grad))
    m.pop('identity')
    m['identity']=object_sha256(m)
    average=copy.deepcopy(net).requires_grad_(False).eval()
    train=OrderedImages(ds,cfg,BATCH,4,SEED)
    val=OrderedImages(test,cfg,BATCH,3,SEED+1)
    optimizer=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=.00075,weight_decay=.03)
    last=root/'last.pth'
    status,history,epoch,offset=full.state()['contrast'],[],1,0
    if resume:
        require(driver.read(root/'manifest.json')==m and not (root/'COMPLETE.json').exists(),'Resume mismatch')
    else:
        atomic(root/'manifest.json',m)
    if resume and last.exists():
        ck=load(last)
        driver.validate_journal(ck,m['identity'])
        epoch,offset,status,history=[ck[k] for k in ('epoch','offset','status','history')]
        net.load_state_dict(ck['model']); average.load_state_dict(ck['average'])
        optimizer.load_state_dict(ck['optimizer'])
        del ck
        log(root,'resume',epoch=epoch,step=(epoch-1)*STEPS+offset)
    else:
        log(root,'init',identity=m['identity'],params=m['params'],public=m['public'])

    def save(ep,j):
        verify_space(root,opt)
        atomic(last,dict(identity=m['identity'],epoch=ep,offset=j,model=net.state_dict(),average=average.state_dict(),
                         status=status,optimizer=optimizer.state_dict(),history=history))

    while not status['stop']:
        order=shuffled(range(len(ds)),SEED+epoch)
        names=[ds.samples[i].file_name for i in order]
        pos=min(len(order),offset*BATCH)
        net.train()
        if pos<len(order):
            for j,b in enumerate(train.order(order[pos:]),offset):
                n=check_batch_names([b],names,pos)
                t=(epoch-1)*STEPS+j+1
                rgb=b['image'].cuda(non_blocking=True)
                raw=driver.encode(backbone,rgb,ref)
                if t==1:
                    require(torch.equal(raw,backbone(rgb,ref)['reg12']),'Frozen RGB feature mismatch')
                    log(root,'preflight',exact=True,shape=list(raw.shape),initial=m['initial'])
                lr,v=step(mods,net,optimizer,raw,truth(b).cuda(),t)
                pos+=n
                if j%60==0 or pos==len(order):
                    require(v.shape==((6,) if epoch>1 else (3,)) and torch.isfinite(v).all() and (v>0).all(),
                            'Inactive path or invalid gradient')
                    log(root,'update',epoch=epoch,n=pos,step=t,lr=lr,local=epoch>1,diag=v.tolist(),
                        peak_mib=torch.cuda.max_memory_reserved()//2**20)
                if t in (1,STEPS+1) or (j+1)%100==0 or pos==len(order):
                    save(epoch,j+1)
                del rgb,raw
        field=digest_state(net['field'].state_dict())
        ctrl=end['history'][epoch-1]
        require(pos==16082 and field==ctrl['field'] and object_sha256(order)==ctrl['order'] and
                digest_state(backbone.state_dict())==m['public'],'Unmatched global training, order or backbone')
        full.blend(average,net,epoch)
        log(root,'coverage',n=pos,epoch=epoch,step=epoch*STEPS,field=field,order=ctrl['order'],public=m['public'],
            local=digest_state(net['local'].state_dict()))
        metrics,a=evaluate(root,m,mods,average,backbone,test,val,driver,epoch)
        better,row=full.update(status,epoch,metrics)
        weights=digest_state(average.state_dict())
        key='reg_'+str(epoch)
        archive=atomic_npz(root/(key+'.npz'),**a)
        item=dict(epoch=epoch,order=ctrl['order'],metrics=metrics,row=row,new_best=better,weights=weights,
                  predictions=archive,field=field)
        if better or (row['passed'] and epoch>=2):
            p=root/(key+'.pth')
            atomic(p,dict(identity=m['identity'],epoch=epoch,model=average.state_dict(),weights=weights,
                          predictions=archive,tau=m['tau'],public=m['public']))
            item['checkpoint']=file_sha256(p)
        history.append(item)
        log(root,'selection',**row,best=status['best'],stop=status['stop'],stale=status['stale'])
        epoch+=1; offset=0
        save(epoch,offset)
    selected={status['best']['epoch']}|{e['epoch'] for e in history[1:] if e['row']['passed']}
    files,checkpoints={},{}
    for ep in sorted(selected):
        key='reg_'+str(ep)
        rec=history[ep-1]
        ckpt,npz=root/(key+'.pth'),root/(key+'.npz')
        require(file_sha256(ckpt)==rec['checkpoint'] and file_sha256(npz)==rec['predictions'],'Saved output changed')
        ck=load(ckpt)
        require(ck['identity']==m['identity'] and ck['tau']==m['tau'] and ck['epoch']==ep and
                ck['predictions']==rec['predictions'] and ck['public']==m['public'],'Checkpoint provenance')
        average.load_state_dict(ck['model'])
        result,a=evaluate(root,m,mods,average,backbone,test,val,driver,ep,True)
        require(digest_state(average.state_dict())==ck['weights']==rec['weights'],'Weight drift')
        with np.load(npz,allow_pickle=False) as saved:
            require(result==rec['metrics'] and set(saved.files)==set(a) and
                    all(np.array_equal(saved[k],v) for k,v in a.items()),'RGB replay mismatch')
        files[key]=rec['predictions']; checkpoints[key]=rec['checkpoint']
        log(root,'verified',epoch=ep,n=4572,exact=True,weights=rec['weights'])
    require(digest_state(backbone.state_dict())==m['public'],'Frozen reference changed')
    atomic(root/'COMPLETE.json',dict(identity=m['identity'],test=True,independent_test=False,exact=True,files=files,
           status=status,history=history,steps=len(history)*STEPS,checkpoints=checkpoints,last=file_sha256(last)))
    log(root,'complete',n=4572,steps=len(history)*STEPS,status=status)


if __name__=='__main__':
    import msvcrt
    parser=argparse.ArgumentParser()
    for k in ('root','source','exchange','addon','trunk','saturation','full','driver','bass'):
        parser.add_argument('--'+k,required=True,type=Path)
    parser.add_argument('--resume',action='store_true')
    args=vars(parser.parse_args())
    root,resume=args.pop('root'),args.pop('resume')
    root.mkdir(exist_ok=resume)
    with (root/'lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            run(root,args,resume)
        except Exception as exc:
            from fate_oia.engine.ci26_base import log
            log(root,'failed',error=type(exc).__name__,message=str(exc)[:550])
            raise
