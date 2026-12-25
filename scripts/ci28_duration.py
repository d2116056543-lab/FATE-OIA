"""Post-hoc duration contrast from the verified final AdamW/SWA state, no test tuning."""
import argparse
import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


PARENT='167772d2e1b6a50f2e601ceeadd940ab85158f468425c7a70e6ea6080900e733'
SOURCE='6139b1cff3b6bd3fd01853a416ad2ba55f4f56c86d79fa60b103cdcf475814d9'
LAST='1027e7708fda42e6ca04be838b6bd33b7fe308d59e0ff4c1db2d1b32b846d323'
END=17


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def check_steps(opt,t):
    groups=opt['param_groups']
    require(len(groups)==1 and abs(groups[0]['lr']-.000075)<1.e-12 and groups[0]['weight_decay']==.03
            and len(opt['state'])>0 and all(int(st['step'])==t for st in opt['state'].values()),'AdamW step drift')
    return len(opt['state'])


def restore(ck,reference,models,average,optimizer,digest):
    last=reference['history'][-1]
    require(ck['identity']==PARENT and ck['epoch']==13 and ck['offset']==0 and
            ck['history']==reference['history'] and ck['status']==reference['status'] and
            ck['status']['best']==last['row'] and ck['status']['stale']==0 and ck['status']['stop'] and
            last['epoch']==12 and not any(v['row']['passed'] for v in ck['history']),'Invalid parent')
    models.load_state_dict(ck['model'])
    average.load_state_dict(ck['average'])
    optimizer.load_state_dict(ck['optimizer'])
    states=check_steps(optimizer.state_dict(),6444)
    require(digest(average['contrast'].state_dict())==last['weights'] and
            digest(models['contrast']['field'].state_dict())==last['field'] and
            digest(models.state_dict())==digest(ck['model']) and digest(optimizer.state_dict())==digest(ck['optimizer']),
            'State restoration mismatch')
    return dict(ck['status'],stop=False),states


def endpoints(history,status):
    # If the original remains best, it is already separately replayed and kept at the parent.
    return sorted({status['epoch']}|{v['epoch'] for v in history if v['row']['passed']}|
                  ({status['best']['epoch']} if status['best']['epoch']>12 else set()))


def run(root,driver,paths,resume):
    from fate_oia.engine.ci26_base import OrderedImages,atomic,digest_state,file_sha256,load,log,object_sha256,truth
    from fate_oia.engine.ci27_replay import atomic_npz
    from fate_oia.engine.train_ci26 import check_batch_names,shuffled,verify_space
    parent=Path('../ci28_regfull01')
    source=parent/'last.pth'
    require(file_sha256(driver)==SOURCE and file_sha256(source)==LAST,'Wrong driver or parent state')
    spec=importlib.util.spec_from_file_location('regfull',driver)
    r=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(r)
    refend=r.read(parent/'COMPLETE.json')
    require(refend['exact'] and refend['identity']==PARENT and refend['steps']==6444 and refend['last']==LAST and
            refend['files']['reg_12']==file_sha256(parent/'reg_12.npz') and
            refend['checkpoints']['reg_12']==file_sha256(parent/'reg_12.pth'),'Parent artifacts changed')
    scratch=root/'origin'
    scratch.mkdir(exist_ok=True)
    cfg,opt,ds,test,groups,backbone,models,base,mods=r.setup(scratch,paths,False)
    full,d,ex,ref=mods
    require(base==r.read(parent/'manifest.json') and base['identity']==PARENT and full.EPOCHS==12,
            'Base recipe differs')
    for ep in range(13,END+1):
        order=shuffled(range(len(ds)),r.SEED+ep)
        require(all(len(set(groups[order[j:j+30]]))>1 for j in range(0,len(order),30)),'No donor')
    # This module was loaded privately from the exact original snapshot.
    full.EPOCHS=END
    body=dict(base,parent=PARENT,parent_state=LAST,parent_complete=file_sha256(parent/'COMPLETE.json'),
              script=file_sha256(Path(__file__)),driver=SOURCE,design=dict(base['design'],epochs=END),
              exploratory=True,first_epoch=13,first_step=6445)
    del body['identity']
    m=dict(identity=object_sha256(body),**body)
    last=root/'last.pth'
    if resume:
        require(r.read(root/'manifest.json')==m and not (root/'COMPLETE.json').exists(),'Cannot resume')
    else:
        atomic(root/'manifest.json',m)
    key=r.KEY
    average=copy.deepcopy(models).requires_grad_(False).eval()
    optimizer=torch.optim.AdamW(models.parameters(),lr=.00075,weight_decay=.03)
    status,nstates=restore(load(source),refend,models,average,optimizer,digest_state)
    train=OrderedImages(ds,cfg,30,4,r.SEED)
    val=OrderedImages(test,cfg,30,3,r.SEED+1)
    history=[]
    if resume and last.exists():
        ck=load(last)
        history,status=ck['history'],ck['status']
        require(ck['identity']==m['identity'] and 12+len(history)==status['epoch']<=END,'Journal drift')
        models.load_state_dict(ck['model'])
        average.load_state_dict(ck['average'])
        optimizer.load_state_dict(ck['optimizer'])
        require(check_steps(optimizer.state_dict(),537*status['epoch'])==nstates,'Missing optimizer slots')
        log(root,'resume',step=537*status['epoch'])
    else:
        log(root,'init',identity=m['identity'],step=6444,states=nstates,weights=digest_state(average[key].state_dict()),
            optimizer=digest_state(optimizer.state_dict()),parent=LAST)
    full.check_binding(models)
    full.check_binding(average)

    def evaluate(ep,replay=False):
        def view(public,b):
            return r.encode(public,b['image'].cuda(non_blocking=True),ref)
        metrics,arrays=full.evaluate(m,root,d,ex,SimpleNamespace(encode=view),backbone,average,val,test,[key],ep,replay)
        return metrics[key],arrays[key]

    while not status['stop']:
        ep=status['epoch']+1
        verify_space(root,opt)
        order=shuffled(range(len(ds)),r.SEED+ep)
        names=[ds.samples[i].file_name for i in order]
        models.train()
        pos=0
        for j,b in enumerate(train.order(order)):
            n=check_batch_names([b],names,pos)
            group=torch.as_tensor(groups[order[pos:pos+n]],device='cuda')
            t=(ep-1)*537+j+1
            raw=r.encode(backbone,b['image'].cuda(non_blocking=True),ref)
            lr,diag=full.train_step(d,ex,ref,models,[key],optimizer,raw,truth(b).cuda(),group,r.SEED,ep,t,537,j==0)
            pos+=n
            if j%60==0 or pos==16082:
                v=diag[key]
                require(v.shape==(13,) and torch.isfinite(v).all() and (v[-5:]>0).all(),'Gradient failure')
                log(root,'update',epoch=ep,n=pos,step=t,lr=lr,feedback=True,diag=v.tolist(),
                    peak_mib=torch.cuda.max_memory_reserved()//2**20)
            del raw
        require(pos==16082 and t==ep*537 and digest_state(backbone.state_dict())==m['public'] and
                check_steps(optimizer.state_dict(),t)==nstates,'Coverage or state mismatch')
        full.blend(average[key],models[key],ep)
        weights=digest_state(average[key].state_dict())
        log(root,'coverage',epoch=ep,n=pos,step=t,order=object_sha256(order),public=m['public'],weights=weights)
        metrics,arr=evaluate(ep)
        better,row=full.update(status,ep,metrics)
        tag='reg_'+str(ep)
        archive=atomic_npz(root/(tag+'.npz'),**arr)
        p=root/(tag+'.pth')
        atomic(p,dict(identity=m['identity'],epoch=ep,model=average[key].state_dict(),weights=weights,
                      predictions=archive,tau=m['tau'],public=m['public']))
        history.append(dict(epoch=ep,order=object_sha256(order),metrics=metrics,row=row,new_best=better,
                            weights=weights,predictions=archive,checkpoint=file_sha256(p)))
        atomic(last,dict(identity=m['identity'],status=status,history=history,model=models.state_dict(),
                         average=average.state_dict(),optimizer=optimizer.state_dict()))
        log(root,'selection',**row,best=status['best'],stop=status['stop'],stale=status['stale'])
    files,checkpoints={},{}
    for ep in endpoints(history,status):
        tag='reg_'+str(ep)
        rec=history[ep-13]
        p,archive=root/(tag+'.pth'),root/(tag+'.npz')
        require(file_sha256(p)==rec['checkpoint'] and file_sha256(archive)==rec['predictions'],'File drift')
        ck=load(p)
        require(ck['identity']==m['identity'] and ck['epoch']==ep and ck['tau']==m['tau'] and
                ck['predictions']==rec['predictions'] and ck['weights']==rec['weights'],'Wrong replay input')
        average[key].load_state_dict(ck['model'])
        full.check_binding(average)
        metrics,new=evaluate(ep,True)
        with np.load(archive,allow_pickle=False) as old:
            require(metrics==rec['metrics'] and digest_state(average[key].state_dict())==rec['weights'] and
                    set(new)==set(old.files) and all(np.array_equal(old[k],new[k]) for k in new),'Replay drift')
        files[tag],checkpoints[tag]=rec['predictions'],rec['checkpoint']
        log(root,'verified',epoch=ep,n=4572,exact=True,weights=rec['weights'])
    require(file_sha256(source)==LAST and digest_state(backbone.state_dict())==m['public'],'Source drift')
    steps=status['epoch']*537
    atomic(root/'COMPLETE.json',dict(identity=m['identity'],test=True,independent_test=False,exact=True,
           exploratory=True,files=files,checkpoints=checkpoints,status=status,history=history,steps=steps,
           additional_steps=steps-6444,last=file_sha256(last),parent=PARENT))
    log(root,'complete',n=4572,steps=steps,status=status)


if __name__=='__main__':
    import msvcrt
    parser=argparse.ArgumentParser()
    for k in ('root','driver','source','exchange','addon','trunk','saturation','full'):
        parser.add_argument('--'+k,required=True,type=Path)
    parser.add_argument('--resume',action='store_true')
    args=vars(parser.parse_args())
    root,resume,driver=args.pop('root'),args.pop('resume'),args.pop('driver')
    root.mkdir(exist_ok=resume)
    with (root/'lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            run(root,driver,args,resume)
        except Exception as exc:
            from fate_oia.engine.ci26_base import log
            log(root,'failed',error=type(exc).__name__,message=str(exc)[:550])
            raise
