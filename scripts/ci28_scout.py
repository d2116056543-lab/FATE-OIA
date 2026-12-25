"""Check action evidence dilution using the frozen pilot. Never serialize RGB features."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


PILOT='0f8cea34e7ab81385cbcf4b57fd87b211c3016d81a09fae4090581f812074232'
CHECKPOINT='b985f0fcb996b1e31928c7dd9b61986eff18bae219b0fe42f145d6d1ab371830'
DESIGN=dict(top=360,coverage=180,fold='training source id modulo 5',ridge=.1,
            sparse=[6,120,.75],regression=.25,auc_drop=.005,
            scope='Frozen pilot, calibration only. Kernel linear probes, no feature files.')


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def read(p):
    return json.loads(p.read_bytes())


def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def context(paths):
    from fate_oia.engine.ci26_base import digest_state,file_sha256,object_sha256,seed_all
    from fate_oia.engine.train_ci26 import source_id,shuffled
    from fate_oia.engine.ci27_data import data,load_plan,split_indices
    folder=Path('../ci28_trunk01')
    tm,te=[read(folder/n) for n in ('manifest.json','COMPLETE.json')]
    spec=read(Path('../ci28_exchange01/manifest.json'))
    require(tm['identity']==te['identity']==PILOT==object_sha256({k:v for k,v in tm.items() if k!='identity'}) and
            not te['test'] and not tm['test'] and tm['source']==source_id()==spec['source'] and
            te['steps']==1556 and te['checkpoint']==CHECKPOINT and tm['split']==spec['split'] and
            all(file_sha256(folder/(k+'.npz'))==v for k,v in te['files'].items()),'Parent changed')
    deps={k:file_sha256(p) for k,p in paths.items()}
    require(all(deps[k]==tm[v] for k,v in [('source','ref'),('exchange','exchange'),('addon','addon'),('trunk','script')]),
            'Pilot modules changed')
    ex,d,trunk=[module(paths[k],k) for k in ('exchange','addon','trunk')]
    ref=ex.load_source(paths['source'])
    cfg,opt,ds,_=data()
    scan=Path('../ci27_scan01/data.json')
    g,split=load_plan(scan,ds)
    groups=np.unique(g,return_inverse=True)[1].reshape(-1)
    train,cal,outer=split_indices(g,split,4)
    fit=sorted(set(train)-set(cal))
    outer=shuffled(outer,23275)
    require([object_sha256(i) for i in (fit,cal,outer)]==tm['split'] and tm['scan']==file_sha256(scan),'Pilot split mismatch')
    cfg['data']['prefetch_factor']=2
    backbone=trunk.RegSmall(Path('../dinov2_vits14_reg4_pretrain.pth')).cuda()
    require(digest_state(backbone.state_dict())==tm['backbone'],'Frozen backbone mismatch')
    seed_all(tm['seed'])
    nets,_=trunk.build(d,ex,ref,None,spec,'cuda')
    require(digest_state(nets['reg12'].state_dict())==tm['initial'][1],'Head mismatch')
    return folder,tm,te,deps,(d,ex,ref,trunk),cfg,opt,ds,backbone,nets,groups,fit,cal,outer


def logits(a,fine,geo):
    w=(a.query@a.key).transpose(0,1)*a.layers.softmax(-1)[:,:,None]
    return F.linear(fine,w.flatten(1)/8.)+F.linear(geo,a.loc)


def measure(d,head,raw):
    fine=raw.flatten(1,2)
    field=head(raw)
    s=logits(head.a,fine,head.geo)
    att=(s/2.5).transpose(1,2).softmax(-1)
    dense=att@fine
    values,ids=att.topk(360,-1)
    peak=values[:,:,:180].sum(-1)
    rec=att.reshape(len(fine),8,144,25).sum(-1)
    require(torch.equal(rec,field['att'][:,[0,1,2,3,25,26,27,28]]),'Attention mismatch')
    sparse=torch.zeros_like(att).scatter(-1,ids,values/values.sum(-1,keepdim=True))@fine
    effective=(-(att*att.clamp_min(1.e-30).log()).sum(-1)).exp()
    support=d.center(field['z'][:,4:].contiguous(),head.prior[4:].logit())@(head.signs*F.softplus(head.factor)).T
    def energy(x):
        nodes=head.a.value(x)
        a=(nodes*head.a.readout).sum(-1)
        vis=a[:,:4]+a[:,4:]@head.residual.T
        rest=head.interact(nodes[:,:4].mean(1))@head.cross.T
        return (vis+support)@head.states.T+rest+head.combos,vis@head.states.T+rest+head.combos
    total,direct=energy(dense)
    require(torch.equal(total,field['energy']),'Readout energy reconstruction failed')
    mean=fine.mean(1)
    dist={k:d.marginal(energy(x)[0],head.states) for k,x in
          [('peak',sparse),('mean',mean[:,None].expand(-1,8,-1))]}
    out=dict(z=field['z'],neff=effective,top=peak,support=support,
             no_bridge=d.marginal(direct,head.states),**dist)
    return out,(mean,dense.flatten(1),sparse.flatten(1))


def kernel_predict(gram,fit,test,ridge):
    k=gram[np.ix_(fit,fit)]
    means=k.mean(0)
    x=k-means-means[:,None]+means.mean()
    x.flat[::len(x)+1]+=ridge*max(1.e-12,float(x.trace()/len(x)))
    b=gram[np.ix_(test,fit)]-means
    b-=b.mean(1,keepdims=True)
    # Dual coefficients including the training-fold intercept, applied to all targets at once.
    w=np.linalg.solve(x,b.T).T
    return w+(1.-w.sum(1,keepdims=True))/len(fit)


def probes(features,groups,y):
    glob,dense,peak=[np.asarray(x,dtype=np.float64) for x in features]
    grams=[z@z.T for z in (glob,dense,peak)]
    pred=np.zeros((len(y),3,4),dtype=np.float64)
    sums=np.zeros((len(y),2))
    folds=groups%5
    for fold in range(5):
        train,test=[np.flatnonzero(z) for z in (folds!=fold,folds==fold)]
        require(len(test)>0 and not set(groups[train])&set(groups[test]),'Group leakage')
        for j,k in enumerate(grams):
            w=kernel_predict(k,train,test,DESIGN['ridge'])
            pred[test,j]=w@y[train,:4]
            if j==0:
                sums[test,0]=np.square(dense[test]-w@dense[train]).sum(1)
                sums[test,1]=np.square(dense[test]-dense[train].mean(0)).sum(1)
    return dict(fold=folds,squared_errors=sums,probe=pred)


@torch.no_grad()
def run(root,paths):
    from fate_oia.engine.ci26_base import OrderedImages,digest_state,file_sha256,object_sha256,atomic,load,log,truth
    from fate_oia.engine.ci27_replay import atomic_npz
    from fate_oia.engine.train_ci26 import check_batch_names,verify_space
    parent,tm,te,deps,mods,cfg,opt,ds,backbone,nets,groups,fit,cal,outer=context(paths)
    verify_space(root,opt)
    ckpt=parent/'last.pth'
    require(file_sha256(ckpt)==CHECKPOINT,'Pilot weights changed')
    ck=load(ckpt)
    require(ck['identity']==PILOT and ck['step']==1556 and digest_state(ck['nets'])==te['weights'],'Checkpoint identity')
    nets.load_state_dict(ck['nets'])
    del ck
    nets.eval()
    d,ex,ref,trunk=mods
    m=dict(script=file_sha256(Path(__file__)),parent=PILOT,checkpoint=CHECKPOINT,modules=deps,source=tm['source'],
           scan=tm['scan'],test=False,feature_cache=False,design=DESIGN,split=tm['split'],cal=1312,backbone=tm['backbone'])
    identity=object_sha256(m)
    atomic(root/'manifest.json',dict(m,identity=identity))
    log(root,'init',identity=identity)
    loader=OrderedImages(ds,cfg,30,4,tm['seed'])
    names=[ds.samples[k].file_name for k in cal]
    pos,rows,pooled=0,{},[[],[],[]]
    for batch in loader.order(cal):
        n=check_batch_names([batch],names,pos)
        raw=backbone(batch['image'].cuda(non_blocking=True),ref)['reg12']
        summary,features=measure(d,nets['reg12'],raw)
        summary['y']=truth(batch).bool()
        for k,v in summary.items():
            rows.setdefault(k,[]).append(v.cpu().numpy())
        for a,b in zip(pooled,features):
            a.append(b.cpu().numpy())
        pos+=n
        if pos%450==0 or pos==len(cal):
            log(root,'eval',n=pos,tag='cal')
    arr={k:np.concatenate(v) for k,v in rows.items()}
    arr.update(names=np.array(names),idx=np.array(cal),group=groups[cal])
    with np.load(parent/'cal.npz',allow_pickle=False) as old:
        require(pos==1312 and all(np.array_equal(arr[k],old[k]) for k in ('names','idx','group','y')) and
                np.array_equal(arr['z'],old['reg12']),'RGB replay mismatch')
    arr.update(probes([np.concatenate(a) for a in pooled],groups[cal],arr['y']))
    require(all(np.isfinite(v).all() for k,v in arr.items() if k!='names') and
            digest_state(nets.state_dict())==te['weights'] and digest_state(backbone.state_dict())==tm['backbone'],
            'Nonfinite or weight change')
    saved=atomic_npz(root/'cal.npz',**arr)
    atomic(root/'COMPLETE.json',dict(identity=identity,files=dict(cal=saved),test=False,n=pos,exact=True,steps=0))
    log(root,'complete',n=pos,steps=0)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for k in ('root','source','exchange','addon','trunk'):
        ap.add_argument('--'+k,type=Path,required=True)
    args=vars(ap.parse_args())
    root=args.pop('root')
    root.mkdir(exist_ok=False)
    try:
        run(root,args)
    except Exception as exc:
        from fate_oia.engine.ci26_base import log
        log(root,'failed',error=type(exc).__name__,message=str(exc)[:550])
        raise
