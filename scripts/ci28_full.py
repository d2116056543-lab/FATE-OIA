"""Paired from-scratch heads; frozen public trunk; test-selected development run."""
import argparse
import copy
import importlib.util
import json
import math
from pathlib import Path
from types import MethodType

import numpy as np
import torch
from torch import nn


ARMS=('route','contrast')
TARGET=[.750000,.753808,.420000,.582839]
METRICS=['Act_mF1','Act_oF1','Exp_mF1','Exp_oF1']
EPOCHS=12
PATIENCE=5


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def module(src,name):
    spec=importlib.util.spec_from_file_location(name,src)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def read(path):
    return json.loads(path.read_bytes())


def state():
    return {name:dict(best=None,epoch=0,stale=0,stop=False) for name in ARMS}


def update(item,epoch,metrics):
    scores=[float(metrics[k]) for k in METRICS]
    require(not item['stop'] and epoch==item['epoch']+1 and all(0.<=v<=1. for v in scores),'Selection order')
    row=dict(epoch=epoch,scores=scores,joint=(scores[0]+scores[2])*.5,
             passed=all(a>=b for a,b in zip(scores,TARGET)))
    item['epoch']=epoch
    # The warm-up lacks the trained feedback policy and is reported, not selectable.
    better=epoch>1 and (item['best'] is None or row['joint']>item['best']['joint'])
    if better:
        item.update(best=row,stale=0)
    elif epoch>1:
        item['stale']+=1
    item['stop']=item['stale']>=PATIENCE or epoch>=EPOCHS
    return better,row


def learning_rate(t,steps):
    r=t/steps
    phase=max(0.,min(1.,(r-.32)/3.68))
    return .00075*min(1.,r/.32)*(.55+.45*math.cos(math.pi*phase))


def make_models(d,ex,ref,st,prior,counts):
    initial=d.build(ex,None,torch.tensor(prior,dtype=torch.float32),
                    torch.tensor(counts,dtype=torch.float32)/sum(counts),ref.polarities())['route']
    arms=nn.ModuleDict({k:copy.deepcopy(initial) for k in ARMS})
    local=arms['contrast']['reader'].a
    local.content=MethodType(st.stable_content,local)
    return arms


@torch.no_grad()
def blend(average,current,epoch):
    if epoch<=2:
        average.load_state_dict(current.state_dict())
    else:
        for dst,src in zip(average.parameters(),current.parameters()):
            dst.lerp_(src,1./(epoch-1))


def threshold(cal):
    # Same disjoint pilot calibration as the paired screening. No scores or labels from test.
    grid=np.linspace(.01,.99,197)
    with np.load(cal,allow_pickle=False) as f:
        p=torch.from_numpy(f['open_g']).double().sigmoid().numpy()
        y=f['y']
    require(len(y)==1312,'Wrong calibration')
    pred=p[:,:,None]>=grid
    f1=2*(pred&y[:,:,None]).sum(0)/np.maximum(1,pred.sum(0)+y.sum(0)[:,None])
    return grid[f1.argmax(1)]


@torch.no_grad()
def predict(d,ex,net,raw,active):
    g,x,i,j,p,need,_,_,_,parts,out=d.plan(ex,net,raw,raw.mean(2),float(active),0.)
    a=net['reader']
    pred=a.demand_state(x,x,torch.ones_like(p['null']))
    pre=a.choose(x,raw.mean(2),i,pred,float(active))[0].topk(8,1).indices
    blind=a.update(p,a.content(ex.pick(raw,pre)),1)
    zero=a.choose(x,raw.mean(2),i,need,0.)[0].topk(8,1).indices
    no_route=a.update(p,a.content(ex.pick(raw,zero)),1)
    # Fixed addresses: isolate the incremental reason-to-action link of the second read.
    direct=a.update(p,parts,1,factor=False)
    action,null=a.a.pool(parts[0],1)
    return dict(z=out['z'],prior=blind['z'],global_z=g['z'],first=p['z'],initial=i,chosen=j,pre=pre,
                no_route=no_route['z'],direct=direct['z'],no_route_ids=zero,
                empty=null[:,:4],signal=action[:,:4],bypass=action[:,4:]@a.residual.T)


def probabilities(logits,flip):
    a=.75*logits[:,:4].astype(float)+.25*flip[:,[0,1,3,2]].astype(float)
    return 1./(1.+np.exp(-np.clip(np.c_[a,logits[:,4:]],-80.,80.)))


@torch.no_grad()
def evaluate(m,root,d,ex,ref,dino,models,loader,ds,active,epoch,replay=False):
    from fate_oia.engine.ci26_base import truth,log,digest_state
    from fate_oia.engine.train_ci26 import check_batch_names
    from fate_oia.engine.ci26_deploy import metrics
    names=[s.file_name for s in ds.samples]
    require(len(set(names))==len(names)==4572,'Incomplete test')
    pos=0
    rows={k:{} for k in active}
    ys=[]
    models.eval()
    for b in loader.order(list(range(len(ds)))):
        n=check_batch_names([b],names,pos)
        raw=ref.encode(dino,b).float()
        flip=ref.encode(dino,{'image':b['image'].flip(-1)}).float()
        for tag in active:
            out=predict(d,ex,models[tag],raw,epoch>1)
            mir=predict(d,ex,models[tag],flip,epoch>1)
            for key in ('z','prior','global_z','first','no_route','direct'):
                out['flip_'+key]=mir[key][:,:4]
            for key in ('initial','chosen','pre','no_route_ids'):
                out['flip_'+key]=mir[key]
            for k,x in out.items():
                rows[tag].setdefault(k,[]).append(x.cpu().numpy())
        ys.append(truth(b).bool().numpy())
        pos+=n
        if pos%1500==0 or pos==len(names):
            log(root,'eval',epoch=epoch,n=pos,replay=replay)
    labels=np.concatenate(ys)
    with np.load('../ci28_stage02/stage.npz',allow_pickle=False) as f:
        require(names==f['names'].tolist() and np.array_equal(labels,f['y']),'Reference labels or order')
    scores,archives={},{}
    for tag in active:
        arr={k:np.concatenate(v) for k,v in rows[tag].items()}
        require(pos==4572 and all(np.isfinite(v).all() for v in arr.values()),'Evaluation')
        p=probabilities(arr['z'],arr['flip_z'])
        b=p>=m['tau']
        scores[tag]=metrics(labels,b)
        archives[tag]=dict(names=np.array(names),y=labels,p=p,tau=np.array(m['tau']),**arr)
        log(root,'test_scores',epoch=epoch,n=pos,arm=tag,replay=replay,
            weights=digest_state(models[tag].state_dict()),scores=[scores[tag][k] for k in METRICS],
            mean_null=arr['empty'].mean(0,dtype=float).tolist(),direct_abs=np.abs(arr['signal']).mean(0,dtype=float).tolist())
    return scores,archives


def resolve(root,source,exchange,addon,saturation,resume):
    from fate_oia.engine.ci26_base import file_sha256,object_sha256,atomic,seed_all,make_base,digest_state
    from fate_oia.engine.ci27_data import data,load_plan
    from fate_oia.engine.train_ci26 import source_id,verify_space
    parent=Path('../ci28_demand02')
    pm=read(parent/'manifest.json')
    pe=read(parent/'COMPLETE.json')
    stage=Path('../ci28_stage02/stage.npz')
    scan=Path('../ci27_scan01/data.json')
    require(pm['source']==source_id() and pe['identity']==pm['identity'] and not pe['test'] and
            pm['ref']==file_sha256(source) and pm['exchange']==file_sha256(exchange) and pm['addon']==file_sha256(addon) and
            pm['scan']==file_sha256(scan) and file_sha256(parent/'cal.npz')==pe['files']['cal'] and
            file_sha256(stage)=='ad5fb0f5bd2f818d66652b841244b17a20bc7dbb41de215b9ca08b236769ca69','Source or calibration')
    sa=Path('../ci28_saturation01')
    require(read(sa/'manifest.json')['script']==file_sha256(saturation) and read(sa/'manifest.json')['parent']==pm['identity']
            and read(sa/'COMPLETE.json')['n']==3124,'Need finished saturation probe')
    cfg,opt,ds,test=data()
    require(len(ds)==16082 and len(test)==4572 and len({i.file_name for i in ds.samples})==16082,'Counts')
    g,_=load_plan(scan,ds)
    group=np.unique(g,return_inverse=True)[1].reshape(-1)
    y=np.asarray([s.action+s.reason for s in ds.samples],np.float32)
    prior=((y.sum(0)+1.)/(len(y)+2.)).tolist()
    counts=(np.bincount((y[:,:4]@2**np.arange(4)).astype(int),minlength=16)+1).tolist()
    ex=module(exchange,'exchange')
    ref=ex.load_source(source)
    d=module(addon,'demand')
    st=module(saturation,'saturation')
    cfg['data']['prefetch_factor']=2
    seed_all(pm['seed'])
    dino=make_base(cfg,opt).foundation.dino.eval().requires_grad_(False)
    require(digest_state(dino.state_dict())==pe['backbone'],'Backbone')
    seed_all(pm['seed'])
    models=make_models(d,ex,ref,st,prior,counts).cuda()
    init=[digest_state(model.state_dict()) for model in models.values()]
    require(init[0]==init[1],'Initial state drift')
    info=dict(script=file_sha256(Path(__file__)),source=pm['source'],scan=pm['scan'],stage=file_sha256(stage),test=True,
        selection='development test joint (Act_mF1+Exp_mF1)/2 from epoch two; independently per arm',
        frozen_public_dino=pe['backbone'],independent_test=False,train=16082,held=4572,seed=pm['seed'],batch=30,
        ref=pm['ref'],exchange=pm['exchange'],addon=pm['addon'],wd=.03,smoke=False,
        views='RGB training; inference .75 original + .25 remapped mirror action logits, original reasons',
        feature_cache=False,targets=TARGET,initial=init,arms=list(ARMS),epochs=EPOCHS,patience=PATIENCE,
        schedule='0.32 epoch LR warm, 0.00075 cosine through epoch 4, then 0.000075; policy epoch 2; SWA 2..current',
        calibration=pe['files']['cal'],parent=pm['identity'],saturation=file_sha256(saturation),
        tau=threshold(parent/'cal.npz').tolist(),prior=prior,counts=counts,
        split='Every training row once per epoch, including the historical train-side calibration subset')
    m=dict(identity=object_sha256(info),**info)
    verify_space(root,opt)
    if resume:
        require(read(root/'manifest.json')==m and not (root/'COMPLETE.json').exists(),'Invalid resume')
    else:
        atomic(root/'manifest.json',m)
    return cfg,opt,ds,test,models,group,m,dino,d,ex,ref


def check_binding(models,st=None):
    for tag,net in models.items():
        local=net['reader'].a
        require(local.content.__self__ is local and
                (local.content.__name__=='stable_content')==(tag=='contrast'),'Pooling binding lost')
        if st is not None and tag=='contrast':
            require(local.content.__func__ is st.stable_content,'Wrong contrast implementation')


def train_step(d,ex,ref,models,active,optimizer,raw,y,group,seed,epoch,t,steps,check):
    n=len(y)
    means=raw.mean(2)
    rng=torch.Generator(device=raw.device).manual_seed(seed+99000+t)
    noise=-torch.empty(n,144,device=raw.device).exponential_(generator=rng).log()
    lr=learning_rate(t,steps)
    optimizer.param_groups[0]['lr']=lr
    optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        donor=ref.nearest(models[active[0]]['field'](raw)['z'].sigmoid(),group)
    diag={}
    for tag in active:
        model=models[tag]
        loss,stat=d.train(ex,'route',model,raw,means,y,donor,noise,epoch-1,check)
        loss.backward()
        norms=[torch.nn.utils.clip_grad_norm_(v,1.,error_if_nonfinite=True) for v in d.buckets(model)]
        diag[tag]=torch.cat((stat,torch.stack(norms))).detach()
    optimizer.step()
    return lr,diag


def preflight(root,models,d,ex,ref,raw,y,group,m,steps):
    from fate_oia.engine.ci26_base import digest_state,log
    trial=copy.deepcopy(models)
    check_binding(trial)
    opt=torch.optim.AdamW(trial.parameters(),lr=.00075,weight_decay=m['wd'])
    for epoch in (1,2):
        _,diag=train_step(d,ex,ref,trial,ARMS,opt,raw,y,group,m['seed'],epoch,1+(epoch-1)*steps,steps,True)
        out=[predict(d,ex,v,raw,epoch>1) for v in trial.values()]
        require(all(torch.isfinite(v).all() for x in out for v in x.values()) and
                torch.equal(out[0]['global_z'],out[1]['global_z']) and
                not torch.equal(out[0]['signal'],out[1]['signal']),'RGB pathway check')
        for v in out:
            require(torch.equal(v['z'][:,4:],v['direct'][:,4:]),'Mediation leaked to reason')
            for key in ('chosen','pre','no_route_ids'):
                require((torch.diff(torch.cat((v['initial'],v[key]),1).sort(1).values,dim=1)>0).all(),'Reused address')
        log(root,'preflight',epoch=epoch,images=len(y),diag={k:v.tolist() for k,v in diag.items()})
    require([digest_state(net.state_dict()) for net in models.values()]==m['initial'],'Preflight mutated model')


def run(root,source,exchange,addon,saturation,resume):
    from fate_oia.engine.ci26_base import (OrderedImages,atomic,digest_state,file_sha256,load,log,
                                           object_sha256,truth)
    from fate_oia.engine.ci27_replay import atomic_npz
    from fate_oia.engine.train_ci26 import shuffled,check_batch_names,verify_space
    cfg,opt,ds,test,models,groups,m,dino,d,ex,ref=resolve(root,source,exchange,addon,saturation,resume)
    average=copy.deepcopy(models).requires_grad_(False)
    for nets in (models,average):
        check_binding(nets)
    batch,seed=m['batch'],m['seed']
    steps=math.ceil(len(ds)/batch)
    require(steps==537,'Steps')
    for e in range(1,EPOCHS+1):
        ids=shuffled(range(len(ds)),seed+e)
        require(all(len(set(groups[ids[j:j+batch]]))>1 for j in range(0,len(ds),batch)),'No foreign donor')
    train=OrderedImages(ds,cfg,batch,4,seed)
    eval_loader=OrderedImages(test,cfg,batch,3,seed+1)
    optimizer=torch.optim.AdamW(models.parameters(),lr=.00075,weight_decay=m['wd'])
    path=root/'last.pth'
    status,history,epoch,j0=state(),[],1,0
    if resume and path.exists():
        ck=load(path)
        require(ck['identity']==m['identity'],'Resume identity')
        models.load_state_dict(ck['model'])
        average.load_state_dict(ck['average'])
        optimizer.load_state_dict(ck['optimizer'])
        epoch,j0,status,history=[ck[k] for k in ('epoch','batches','status','history')]
        require(0<=j0<=steps and 1<=epoch<=EPOCHS+1 and len(history)==epoch-1,'Resume progress')
        del ck
        log(root,'resume',epoch=epoch,step=(epoch-1)*steps+j0)
    else:
        log(root,'init',identity=m['identity'],weights=m['initial'],params=sum(p.numel() for p in models['route'].parameters()))
    def save(e,j):
        verify_space(root,opt)
        atomic(path,dict(identity=m['identity'],epoch=e,batches=j,model=models.state_dict(),
                         average=average.state_dict(),optimizer=optimizer.state_dict(),status=status,history=history))
    while epoch<=EPOCHS:
        active=[k for k in ARMS if not status[k]['stop']]
        if not active:
            break
        models.train()
        order=shuffled(range(len(ds)),seed+epoch)
        names=[ds.samples[i].file_name for i in order]
        pos=min(len(order),j0*batch)
        if pos<len(order):
            for j,b in enumerate(train.order(order[pos:]),j0):
                n=check_batch_names([b],names,pos)
                gid=torch.as_tensor(groups[order[pos:pos+n]],device='cuda')
                raw=ref.encode(dino,b).float()
                y=truth(b).cuda()
                t=(epoch-1)*steps+j+1
                if t==1:
                    preflight(root,models,d,ex,ref,raw,y,gid,m,steps)
                lr,diag=train_step(d,ex,ref,models,active,optimizer,raw,y,gid,seed,epoch,t,steps,j==0)
                pos+=n
                if j%60==0 or pos==len(order):
                    log(root,'update',step=t,epoch=epoch,n=pos,lr=lr,feedback=epoch>1,
                        diag={k:v.tolist() for k,v in diag.items()},peak_mib=torch.cuda.max_memory_reserved()//2**20)
                if t==1 or (j+1)%100==0 or pos==len(order):
                    save(epoch,j+1)
        fields={k:digest_state(models[k]['field'].state_dict()) for k in active}
        require(pos==len(order) and len(set(fields.values()))==1,'Image coverage or unpaired global field')
        for tag in active:
            blend(average[tag],models[tag],epoch)
        log(root,'coverage',epoch=epoch,n=pos,step=epoch*steps,order=object_sha256(order),fields=fields)
        scores,archives=evaluate(m,root,d,ex,ref,dino,average,eval_loader,test,active,epoch)
        entry=dict(epoch=epoch,order=object_sha256(order),fields=fields,arms={})
        for tag in active:
            better,row=update(status[tag],epoch,scores[tag])
            key=tag+'_'+str(epoch)
            weights=digest_state(average[tag].state_dict())
            disk=atomic_npz(root/(key+'.npz'),**archives[tag])
            record=dict(row=row,metrics=scores[tag],new_best=better,weights=weights,predictions=disk)
            if better:
                ckfile=root/(key+'.pth')
                atomic(ckfile,dict(identity=m['identity'],tag=tag,epoch=epoch,model=average[tag].state_dict(),
                                   weights=weights,predictions=disk,tau=m['tau']))
                record['checkpoint']=file_sha256(ckfile)
            entry['arms'][tag]=record
            log(root,'selection',epoch=epoch,arm=tag,**{k:v for k,v in row.items() if k!='epoch'},
                best=status[tag]['best'],stale=status[tag]['stale'],stop=status[tag]['stop'])
        history.append(entry)
        epoch+=1
        j0=0
        save(epoch,j0)
    require(all(s['stop'] and s['best'] for s in status.values()),'Premature end')
    files,checkpoints={},{}
    for tag in ARMS:
        e=status[tag]['best']['epoch']
        key=tag+'_'+str(e)
        rec=history[e-1]['arms'][tag]
        ckfile=root/(key+'.pth')
        require(file_sha256(ckfile)==rec['checkpoint'] and file_sha256(root/(key+'.npz'))==rec['predictions'],'Best disk hash')
        ck=load(ckfile)
        require((ck['identity'],ck['tag'],ck['epoch'],ck['tau'])==(m['identity'],tag,e,m['tau']),'Best identity')
        average[tag].load_state_dict(ck['model'])
        check_binding(average)
        require(digest_state(average[tag].state_dict())==rec['weights']==ck['weights'],'Best weights')
        score,arr=evaluate(m,root,d,ex,ref,dino,average,eval_loader,test,[tag],e,True)
        with np.load(root/(key+'.npz'),allow_pickle=False) as refdata:
            require(score[tag]==rec['metrics'] and set(refdata.files)==set(arr[tag]) and
                    all(np.array_equal(refdata[k],v) for k,v in arr[tag].items()),'RGB replay mismatch')
        files[key]=rec['predictions']
        checkpoints[key]=rec['checkpoint']
        log(root,'verified',epoch=e,arm=tag,n=4572,exact=True,weights=rec['weights'])
    # Retain an equal-epoch pair even if independent model selection chose different epochs.
    matched=min(status['contrast']['best']['epoch'],status['route']['epoch'])
    for tag in ARMS:
        key=tag+'_'+str(matched)
        files[key]=history[matched-1]['arms'][tag]['predictions']
    require(digest_state(dino.state_dict())==m['frozen_public_dino'],'Backbone drift')
    atomic(root/'COMPLETE.json',dict(identity=m['identity'],files=files,test=True,status=status,history=history,
            steps=len(history)*steps,matched=matched,checkpoints=checkpoints,last=file_sha256(path),exact=True))
    log(root,'complete',n=4572,steps=len(history)*steps,matched=matched,status=status)


if __name__=='__main__':
    import msvcrt
    parser=argparse.ArgumentParser()
    for k in ('root','source','exchange','addon','saturation'):
        parser.add_argument('--'+k,type=Path,required=True)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    args.root.mkdir(exist_ok=args.resume)
    with (args.root/'lock').open('a+b') as fp:
        fp.seek(0)
        msvcrt.locking(fp.fileno(),msvcrt.LK_NBLCK,1)
        try:
            run(**vars(args))
        except Exception as exc:
            from fate_oia.engine.ci26_base import log
            log(args.root,'failed',error=type(exc).__name__,message=str(exc)[:650])
            raise
