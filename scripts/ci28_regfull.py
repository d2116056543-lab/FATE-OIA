"""Full RGB confirmation of the frozen register backbone; no pilot task weights."""
import argparse
import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn


SEED, BATCH, STEPS = 282113, 30, 537
KEY = 'contrast'
DESIGN = dict(depth=[3,7,12], frozen=True, input=[360,640], grid=[45,80], resample=[630,1120],
              skip_tokens=5, warmup_epochs=1, epochs=12, patience=5, lr=.00075, wd=.03,
              schedule='0.32 epoch warmup, cosine to epoch 4, floor 0.000075; SWA from epoch 2',
              inference='action logits: .75 original + .25 remapped mirror; original reasons',
              selection='development test mean of Act_mF1 and Exp_mF1 from epoch 2; replay all passes and best',
              calibration='historical open_g train-side cuts; reg12 calibration diagnostic only',
              reader='8+8 stable-content, feedback from epoch 2, fixed-budget route and donor swap training')


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    return json.loads(path.read_bytes())


def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


@torch.no_grad()
def encode(backbone,images,ref):
    require(images.shape[1:]==(3,360,640) and not backbone.training,'Input or frozen mode')
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=images.is_cuda):
        h=backbone.prepare(images)
        levels=[]
        for depth,block in enumerate(backbone.blocks,1):
            h=block(h)
            if depth in DESIGN['depth']:
                levels.append(backbone.norm(h)[:,5:])
    raw=ref.reducer(torch.stack(levels,1)).float()
    require(raw.shape==(len(images),144,25,1152) and not raw.requires_grad,'Spatial layout or gradient leak')
    return raw


def validate_journal(ck,identity):
    require(ck['identity']==identity and 1<=ck['epoch']<=13 and 0<=ck['offset']<=STEPS and
            ck['epoch']-1==len(ck['history'])==ck['status']['epoch'] and
            (ck['epoch']<13 or ck['status']['stop']) and (not ck['status']['stop'] or not ck['offset']),
            'Invalid resume journal')


def setup(root,paths,resume):
    from fate_oia.engine.ci26_base import atomic,digest_state,file_sha256,object_sha256,seed_all
    from fate_oia.engine.ci27_data import data,load_plan
    from fate_oia.engine.train_ci26 import source_id,verify_space,shuffled
    pilot=Path('../ci28_trunk01')
    control=Path('../ci28_full01')
    pm,pe=[read(pilot/k) for k in ('manifest.json','COMPLETE.json')]
    bm,be=[read(control/k) for k in ('manifest.json','COMPLETE.json')]
    require(pm['identity']==pe['identity']=='0f8cea34e7ab81385cbcf4b57fd87b211c3016d81a09fae4090581f812074232'
            and bm['identity']==be['identity']=='0ccd45e9eb3996372d668d3a26630686557d6d7df36c8e1667ef88e7ffe074a0'
            and all(r['identity']==object_sha256({k:v for k,v in r.items() if k!='identity'}) for r in (pm,bm))
            and not pe['test'] and pe['n']==3124 and pe['steps']==1556 and be['exact'] and bm['test']
            and pm['source']==bm['source']==source_id() and pm['backbone']==pe['backbone'] and
            all(file_sha256(pilot/(k+'.npz'))==v for k,v in pe['files'].items()),'Reference identity')
    target=dict(source=pm['ref'],exchange=pm['exchange'],addon=pm['addon'],trunk=pm['script'],
                full=bm['script'],saturation=bm['saturation'])
    require({k:file_sha256(v) for k,v in paths.items()}==target,'Source fingerprint')
    full,d,ex,st,trunk=[module(paths[k],k) for k in ('full','addon','exchange','saturation','trunk')]
    ref=ex.load_source(paths['source'])
    cfg,opt,ds,test=data()
    scan=Path('../ci27_scan01/data.json')
    cal=Path('../ci28_demand02/cal.npz')
    require(file_sha256(scan)==bm['scan']==pm['scan'] and file_sha256(cal)==bm['calibration'] and
            file_sha256(Path('../ci28_stage02/stage.npz'))==bm['stage'] and len(ds)==16082 and len(test)==4572
            and len({s.file_name for s in ds.samples})==16082 and not {s.file_name for s in ds.samples}.intersection(
                s.file_name for s in test.samples),'RGB protocol')
    g,_=load_plan(scan,ds)
    groups=np.unique(g,return_inverse=True)[1].reshape(-1)
    y=np.asarray([s.action+s.reason for s in ds.samples],np.float32)
    prior=((y.sum(0)+1.)/(len(y)+2.)).tolist()
    counts=(np.bincount((y[:,:4]@2**np.arange(4)).astype(int),minlength=16)+1).tolist()
    tau=full.threshold(cal).tolist()
    require(prior==bm['prior'] and counts==bm['counts'] and tau==bm['tau'] and SEED==bm['seed']==pm['seed'] and
            full.TARGET==bm['targets'] and full.PATIENCE==5 and full.EPOCHS==12,'Prior, threshold or schedule')
    for ep in range(1,13):
        ids=shuffled(range(len(ds)),SEED+ep)
        require(all(len(set(groups[ids[j:j+BATCH]]))>1 for j in range(0,len(ds),BATCH)),'Missing donor')
    cfg['data']['prefetch_factor']=2
    backbone=trunk.RegSmall(Path('../dinov2_vits14_reg4_pretrain.pth')).cuda()
    require(digest_state(backbone.state_dict())==pm['backbone'] and pm['weight_sha']==trunk.SHA and
            not any(p.requires_grad for p in backbone.parameters()),'Wrong public trunk')
    seed_all(SEED)
    models=nn.ModuleDict({KEY:full.make_models(d,ex,ref,st,prior,counts)[KEY]}).cuda()
    full.check_binding(models,st)
    initial=digest_state(models[KEY].state_dict())
    require(initial==bm['initial'][1],'Task initialization differs from frozen control')
    body=dict(script=file_sha256(Path(__file__)),modules=target,source=bm['source'],scan=bm['scan'],stage=bm['stage'],
              pilot=pm['identity'],control=bm['identity'],public=pm['backbone'],weight_sha=trunk.SHA,
              calibration=bm['calibration'],secondary_calibration=pe['files']['cal'],feature_cache=False,
              train=16082,held=4572,test=True,independent_test=False,seed=SEED,batch=BATCH,
              targets=full.TARGET,tau=tau,initial=initial,design=DESIGN)
    m=dict(identity=object_sha256(body),**body)
    require(verify_space(root,opt)>=1100,'Insufficient checkpoint space')
    if resume:
        require(read(root/'manifest.json')==m and not (root/'COMPLETE.json').exists(),'Resume mismatch')
    else:
        atomic(root/'manifest.json',m)
    return cfg,opt,ds,test,groups,backbone,models,m,(full,d,ex,ref)


def run(root,paths,resume):
    from fate_oia.engine.ci26_base import OrderedImages,atomic,digest_state,file_sha256,load,log,object_sha256,truth
    from fate_oia.engine.ci27_replay import atomic_npz
    from fate_oia.engine.train_ci26 import check_batch_names,shuffled,verify_space
    cfg,opt,ds,test,groups,backbone,models,m,mods=setup(root,paths,resume)
    full,d,ex,ref=mods
    average=copy.deepcopy(models).requires_grad_(False).eval()
    full.check_binding(average)
    train=OrderedImages(ds,cfg,BATCH,4,SEED)
    val=OrderedImages(test,cfg,BATCH,3,SEED+1)
    optimizer=torch.optim.AdamW(models.parameters(),lr=DESIGN['lr'],weight_decay=DESIGN['wd'])
    last=root/'last.pth'
    status,history,epoch,offset=full.state()[KEY],[],1,0
    if resume and last.exists():
        ck=load(last)
        validate_journal(ck,m['identity'])
        epoch,offset,status,history=[ck[k] for k in ('epoch','offset','status','history')]
        models.load_state_dict(ck['model'])
        average.load_state_dict(ck['average'])
        optimizer.load_state_dict(ck['optimizer'])
        del ck
        log(root,'resume',epoch=epoch,step=(epoch-1)*STEPS+offset)
    else:
        log(root,'init',identity=m['identity'],params=sum(p.numel() for p in models.parameters()),public=m['public'])

    def save(ep,j):
        verify_space(root,opt)
        atomic(last,dict(identity=m['identity'],epoch=ep,offset=j,model=models.state_dict(),average=average.state_dict(),
                         status=status,optimizer=optimizer.state_dict(),history=history))

    def evaluate(ep,replay=False):
        def view(public,b):
            return encode(public,b['image'].cuda(non_blocking=True),ref)
        metrics,arrays=full.evaluate(m,root,d,ex,SimpleNamespace(encode=view),backbone,average,val,test,[KEY],ep,replay)
        return metrics[KEY],arrays[KEY]

    while not status['stop']:
        order=shuffled(range(len(ds)),SEED+epoch)
        names=[ds.samples[i].file_name for i in order]
        pos=min(len(order),offset*BATCH)
        models.train()
        if pos<len(order):
            for j,b in enumerate(train.order(order[pos:]),offset):
                n=check_batch_names([b],names,pos)
                group=torch.as_tensor(groups[order[pos:pos+n]],device='cuda')
                t=(epoch-1)*STEPS+j+1
                images=b['image'].cuda(non_blocking=True)
                raw=encode(backbone,images,ref)
                if t==1:
                    require(torch.equal(raw,backbone(images,ref)['reg12']),'Frozen pilot feature mismatch')
                    log(root,'preflight',exact=True,shape=list(raw.shape),initial=m['initial'])
                lr,diag=full.train_step(d,ex,ref,models,[KEY],optimizer,raw,truth(b).cuda(),group,SEED,epoch,t,STEPS,j==0)
                pos+=n
                if j%60==0 or pos==len(order):
                    v=diag[KEY]
                    require(v.shape==(13,) and torch.isfinite(v).all() and (v[-5:]>0).all(),'Inactive head or invalid gradient')
                    log(root,'update',epoch=epoch,n=pos,step=t,lr=lr,feedback=epoch>1,diag=v.tolist(),
                        peak_mib=torch.cuda.max_memory_reserved()//2**20)
                if t in (1,STEPS+1) or (j+1)%100==0 or pos==len(order):
                    save(epoch,j+1)
                del raw,images
        require(pos==16082 and digest_state(backbone.state_dict())==m['public'],'Missing images or changed backbone')
        full.blend(average[KEY],models[KEY],epoch)
        order_hash=object_sha256(order)
        field=digest_state(models[KEY]['field'].state_dict())
        log(root,'coverage',epoch=epoch,n=pos,step=epoch*STEPS,order=order_hash,field=field,public=m['public'])
        metrics,arr=evaluate(epoch)
        better,row=full.update(status,epoch,metrics)
        weights=digest_state(average[KEY].state_dict())
        key='reg_'+str(epoch)
        archive=atomic_npz(root/(key+'.npz'),**arr)
        item=dict(epoch=epoch,order=order_hash,metrics=metrics,row=row,new_best=better,weights=weights,
                  predictions=archive,field=field)
        if better or (row['passed'] and epoch>=2):
            p=root/(key+'.pth')
            atomic(p,dict(identity=m['identity'],epoch=epoch,model=average[KEY].state_dict(),weights=weights,
                          predictions=archive,tau=m['tau'],public=m['public']))
            item['checkpoint']=file_sha256(p)
        history.append(item)
        log(root,'selection',**row,best=status['best'],stop=status['stop'],stale=status['stale'])
        epoch+=1
        offset=0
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
        average[KEY].load_state_dict(ck['model'])
        full.check_binding(average)
        score,arr=evaluate(ep,True)
        require(digest_state(average[KEY].state_dict())==ck['weights']==rec['weights'],'Weight drift')
        with np.load(npz,allow_pickle=False) as old:
            require(score==rec['metrics'] and set(old.files)==set(arr) and all(np.array_equal(old[k],v) for k,v in arr.items()),
                    'RGB replay mismatch')
        files[key]=rec['predictions']
        checkpoints[key]=rec['checkpoint']
        log(root,'verified',epoch=ep,n=4572,exact=True,weights=rec['weights'])
    require(digest_state(backbone.state_dict())==m['public'],'Frozen reference changed')
    atomic(root/'COMPLETE.json',dict(identity=m['identity'],test=True,independent_test=False,exact=True,files=files,
           status=status,history=history,steps=len(history)*STEPS,checkpoints=checkpoints,last=file_sha256(last)))
    log(root,'complete',n=4572,steps=len(history)*STEPS,status=status)


if __name__=='__main__':
    import msvcrt
    parser=argparse.ArgumentParser()
    for k in ('root','source','exchange','addon','trunk','saturation','full'):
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
