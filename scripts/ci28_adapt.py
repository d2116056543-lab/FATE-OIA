"""Full RGB development run. One adapted scene encoder and an isolated two-read residual."""
import argparse
import copy
import importlib.util
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn


SEED, BATCH, STEPS = 282113, 30, 537
KEY = 'contrast'
DESIGN = dict(warmup=1,head_lr=.00075,tail_lr=.000012,weight_decay=.03,tail_layers=[8,9,10,11],
              epochs=12,patience=5,selection='max mean of two macro F1 from epoch 2, development test',
              gradient='global task loss to tail; local value, route, counterfactual and donor detached at tail',
              route='stable original two reads, 8+8 cells; first read feedback from epoch 2',
              calibration='fixed original training-side thresholds for direct comparison',
              averaging='SWA over epochs 2..current incl. tail; no test-time adaptation',
              mirror='0.75 original + 0.25 mirror action logits; original reason logits')


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def read(path):
    return json.loads(path.read_bytes())


def schedule(full,t):
    u=min(1.,max(0.,(t-STEPS)/(3*STEPS)))
    tail=DESIGN['tail_lr']*min(1.,u/.08)*(.55+.45*math.cos(math.pi*max(0.,u-.08)/.92))
    return full.learning_rate(t,STEPS),tail


def build(full,d,ex,ref,st,backbone,prior,counts):
    device=next(backbone.parameters()).device
    net=full.make_models(d,ex,ref,st,prior,counts)[KEY].to(device)
    tail=copy.deepcopy(backbone.blocks[7:11]).eval().requires_grad_(True)
    bundle=nn.ModuleDict(dict(net=net,tail=tail))
    check(len(tail)==4 and all(not p.requires_grad for p in backbone.parameters()),'Public backbone not frozen')
    check(set(map(id,bundle.parameters())).isdisjoint(map(id,backbone.parameters())),'Shared trainable weights')
    return bundle


def optimizer_for(model):
    return torch.optim.AdamW([dict(params=model['net'].parameters()),dict(params=model['tail'].parameters())],
                              weight_decay=DESIGN['weight_decay'])


def encode(joint,ref,backbone,model,images,active):
    prefix=joint.prefix(backbone,images)
    tail=model['tail'] if active else backbone.blocks[7:11]
    return joint.finish(ref,backbone,tail,prefix)


def step(mods,model,opt,backbone,images,y,group,t,audit):
    full,d,ex,ref,joint=mods
    active=t>STEPS
    net,tail=model['net'],model['tail']
    net.train()
    tail.eval()
    opt.zero_grad(set_to_none=True)
    rates=schedule(full,t)
    for pg,lr in zip(opt.param_groups,rates):
        pg['lr']=lr
    raw=encode(joint,ref,backbone,model,images,active)
    if audit and images.is_cuda and t<=STEPS+1:
        check(torch.equal(raw.detach(),ref.encode(SimpleNamespace(backbone=backbone),{'image':images}).float()),
              'Prefix/tail split changed initial RGB features')
    scene=net['field'](raw)
    donor=ref.nearest(scene['z'].detach().sigmoid(),group)
    rng=torch.Generator(device=raw.device).manual_seed(SEED+99000+t)
    noise=-torch.empty(len(y),144,device=raw.device).exponential_(generator=rng).log()
    # Reuse the live scene graph exactly once. The private local and foreign paths
    # must not train the visual encoder to classify the donor as the current image.
    split={'field':lambda _:scene,'reader':net['reader']}
    local=raw.detach()
    loss,diag=d.train(ex,'route',split,local,local.mean(2),y,donor,noise,int(active),audit)
    signals=None
    if audit and active:
        signals=joint.check_paths(scene,net['field'],tail,y,d)
        main=d.losses(scene,y,net['field'].prior)[0].mean()+.20*ex.ranking(scene['z'],y)
        grads=torch.autograd.grad((loss,main),raw,grad_outputs=(torch.ones_like(loss),-torch.ones_like(main)),
                                  retain_graph=True)[0]
        check(grads.abs().max()<1.e-7,'Local branch changed visual gradients')
    loss.backward()
    norms=[nn.utils.clip_grad_norm_(p,1.,error_if_nonfinite=True) for p in d.buckets(net)]
    # With no grads, clip_grad_norm_ returns a CPU zero on some PyTorch releases.
    if not active:
        check(all(p.grad is None for p in tail.parameters()),'Warmup updated visual tail')
    norms.append(nn.utils.clip_grad_norm_(tail.parameters(),1.,error_if_nonfinite=True) if active else diag.new_zeros(()))
    if audit:
        check(not any(p.grad is not None for p in backbone.parameters()) and bool(norms[-1]>0)==active,
              'Incorrect frozen / trainable visual layers')
        check(all(norm>0 for norm in norms[:-1]),'Untrained reader group')
    opt.step()
    return rates,torch.cat((diag,torch.stack(norms))).detach(),signals


def preflight(mods,model,backbone,images,y,group):
    clone=copy.deepcopy(model)
    opt=optimizer_for(clone)
    full,d,ex,ref,joint=mods
    result=[]
    for t in (1,STEPS+1):
        rates,diag,signal=step(mods,clone,opt,backbone,images,y,group,t,True)
        with torch.no_grad():
            v=encode(joint,ref,backbone,clone,images,t>STEPS)
            z=full.predict(d,ex,clone['net'],v,t>STEPS)
            check(torch.isfinite(z['z']).all() and torch.equal(z['direct'][:,4:],z['z'][:,4:]),'Readout path')
            for k in ('chosen','pre','no_route_ids'):
                check((torch.diff(torch.cat((z['initial'],z[k]),1).sort(1).values,dim=1)>0).all(),'Duplicate read')
            result.append(dict(t=t,rates=rates,diag=diag.tolist(),visual=signal))
    return result


def evaluation_models(average):
    return nn.ModuleDict({KEY:average['net']}).eval()


def setup(root,paths,resume,warmup):
    from fate_oia.engine.ci26_base import atomic,digest_state,file_sha256,make_base,object_sha256,seed_all
    from fate_oia.engine.ci27_data import data,load_plan
    from fate_oia.engine.train_ci26 import source_id,verify_space
    pilot=Path('../ci28_joint01')
    base=Path('../ci28_full01')
    pm,pe=[read(pilot/k) for k in ('manifest.json','COMPLETE.json')]
    bm,be=[read(base/k) for k in ('manifest.json','COMPLETE.json')]
    check(pe['identity']==pm['identity'] and not pe['test'] and pe['n']==3124 and pe['steps']==1556 and
          bm['identity']==be['identity'] and be['exact'] and bm['test'] and pm['source']==bm['source']==source_id()
          and all(file_sha256(pilot/(k+'.npz'))==v for k,v in pe['files'].items()),'Parents changed')
    target=dict(source=pm['ref'],exchange=pm['exchange'],addon=pm['addon'],joint=pm['script'],
                full=bm['script'],saturation=bm['saturation'])
    check({k:file_sha256(v) for k,v in paths.items()}==target,'Source fingerprint')
    full,d,ex,st,joint=[module(paths[k],k) for k in ('full','addon','exchange','saturation','joint')]
    ref=ex.load_source(paths['source'])
    cfg,opt,ds,test=data()
    scan=Path('../ci27_scan01/data.json')
    cal=Path('../ci28_demand02/cal.npz')
    check(file_sha256(scan)==bm['scan']==pm['scan'] and file_sha256(cal)==bm['calibration'] and
          file_sha256(Path('../ci28_stage02/stage.npz'))==bm['stage'] and len(ds)==16082 and len(test)==4572 and
          len(set(s.file_name for s in ds.samples))==16082 and math.ceil(len(ds)/BATCH)==STEPS,'Protocol')
    g,_=load_plan(scan,ds)
    groups=np.unique(g,return_inverse=True)[1].reshape(-1)
    y=np.asarray([s.action+s.reason for s in ds.samples],np.float32)
    prior=((y.sum(0)+1.)/(len(y)+2.)).tolist()
    counts=(np.bincount((y[:,:4]@2**np.arange(4)).astype(int),minlength=16)+1).tolist()
    tau=full.threshold(cal).tolist()
    check(prior==bm['prior'] and counts==bm['counts'] and tau==bm['tau'] and SEED==bm['seed']==pm['seed'] and
          full.TARGET==bm['targets'] and full.PATIENCE==5 and full.EPOCHS==12,'Priors, cuts or schedule')
    cfg['data']['prefetch_factor']=2
    seed_all(SEED)
    public=make_base(cfg,opt).foundation.dino.eval().requires_grad_(False)
    check(digest_state(public.state_dict())==pe['backbone']==bm['frozen_public_dino'],'Visual reference')
    seed_all(SEED)
    model=build(full,d,ex,ref,st,public.backbone,prior,counts)
    check(digest_state(model['net'].state_dict())==bm['initial'][1] and
          digest_state(model['tail'].state_dict())==pm['initial'],'Initialization changed')
    full.check_binding({KEY:model['net']},st)
    info=dict(script=file_sha256(Path(__file__)),modules=target,source=bm['source'],scan=bm['scan'],stage=bm['stage'],
        pilot=pm['identity'],control=bm['identity'],public=pe['backbone'],calibration=bm['calibration'],
        feature_cache=False,train=16082,held=4572,test=True,independent_test=False,seed=SEED,batch=BATCH,
        targets=full.TARGET,tau=tau,design=DESIGN,initial=digest_state(model.state_dict()),initial_tail=pm['initial'])
    if warmup:
        old=read(warmup/'manifest.json')
        body={k:v for k,v in old.items() if k!='identity'}
        check(object_sha256(body)==old['identity'] and body==dict(info,script=old['script']) and
              old['script']=='b8b0c7b20b39ad038d30d81769b524c89db0bfdb066cff3e059e20f753972bce',
              'Warmup source or training configuration changed')
        ckhash=file_sha256(warmup/'last.pth')
        check(ckhash=='e6088731e3436193c3c93f027607d7f0494493c487da441fa3b1442b01db5f96' and
              not (warmup/'COMPLETE.json').exists(),'Unverified interrupted checkpoint')
        info['inherit']=dict(identity=old['identity'],checkpoint=ckhash,events=file_sha256(warmup/'events.jsonl'))
    m=dict(identity=object_sha256(info),**info)
    check(verify_space(root,opt)>=1600,'Insufficient space for checkpoint journal')
    if resume:
        check(read(root/'manifest.json')==m and not (root/'COMPLETE.json').exists(),'Resume mismatch')
    else:
        atomic(root/'manifest.json',m)
    return cfg,opt,ds,test,groups,public,model,m,(full,d,ex,ref,joint),be['history'][0]


def run(root,paths,resume,warmup=None):
    from fate_oia.engine.ci26_base import OrderedImages,atomic,digest_state,file_sha256,load,log,object_sha256,truth
    from fate_oia.engine.ci27_replay import atomic_npz
    from fate_oia.engine.train_ci26 import check_batch_names,shuffled,verify_space
    cfg,opt,ds,test,groups,public,model,m,mods,control=setup(root,paths,resume,warmup)
    full,d,ex,ref,joint=mods
    backbone=public.backbone
    average=copy.deepcopy(model).requires_grad_(False).eval()
    full.check_binding({KEY:average['net']})
    train=OrderedImages(ds,cfg,BATCH,4,SEED)
    eval_loader=OrderedImages(test,cfg,BATCH,3,SEED+1)
    optimizer=optimizer_for(model)
    status=full.state()[KEY]
    epoch,offset,history=1,0,[]
    last=root/'last.pth'
    if (resume and last.exists()) or warmup:
        inherited=not last.exists()
        ck=load(warmup/'last.pth' if inherited else last)
        check(ck['identity']==(m['inherit']['identity'] if inherited else m['identity']),'Run identity')
        epoch,offset,status,history=[ck[k] for k in ('epoch','offset','status','history')]
        check(1<=epoch<=13 and 0<=offset<=STEPS and len(history)==status['epoch']==epoch-1,'Invalid journal')
        if inherited:
            check(epoch==1 and offset==STEPS and not history and status==full.state()[KEY],'Not a warmup boundary')
        model.load_state_dict(ck['model'])
        average.load_state_dict(ck['average'])
        optimizer.load_state_dict(ck['optimizer'])
        del ck
        log(root,'resume',epoch=epoch,step=(epoch-1)*STEPS+offset,inherited=inherited)
    else:
        log(root,'init',identity=m['identity'],params=[sum(p.numel() for p in model[k].parameters()) for k in ('net','tail')])

    def save(ep,j):
        verify_space(root,opt)
        atomic(last,dict(identity=m['identity'],epoch=ep,offset=j,model=model.state_dict(),average=average.state_dict(),
                         status=status,optimizer=optimizer.state_dict(),history=history))

    def evaluate(ep,replay=False):
        def view(trunk,b):
            return encode(joint,ref,trunk.backbone,average,b['image'].cuda(non_blocking=True),ep>1)
        average.eval()
        scores,arrays=full.evaluate(m,root,d,ex,SimpleNamespace(encode=view),public,evaluation_models(average),
                                    eval_loader,test,[KEY],ep,replay)
        return scores[KEY],arrays[KEY]

    while not status['stop']:
        order=shuffled(range(len(ds)),SEED+epoch)
        names=[ds.samples[i].file_name for i in order]
        pos=min(len(order),offset*BATCH)
        if pos<len(order):
            for j,b in enumerate(train.order(order[pos:]),offset):
                n=check_batch_names([b],names,pos)
                y=truth(b).cuda()
                images=b['image'].cuda(non_blocking=True)
                g=torch.as_tensor(groups[order[pos:pos+n]],device='cuda')
                t=(epoch-1)*STEPS+j+1
                if t==1:
                    trials=preflight(mods,model,backbone,images,y,g)
                    check(digest_state(model.state_dict())==m['initial'],'Preflight changed training')
                    log(root,'preflight',trials=trials)
                rates,diag,signal=step(mods,model,optimizer,backbone,images,y,g,t,j==0)
                pos+=n
                if j%60==0 or pos==len(order):
                    log(root,'update',step=t,epoch=epoch,n=pos,schedule=rates,signal=signal,diag=diag.tolist(),
                        peak_mib=torch.cuda.max_memory_reserved()//2**20)
                if t in (1,STEPS+1) or (j+1)%150==0 or pos==len(order):
                    save(epoch,j+1)
        tail=digest_state(model['tail'].state_dict())
        field=digest_state(model['net']['field'].state_dict())
        check(pos==len(order) and (tail==m['initial_tail'])==(epoch==1),'Tail or coverage')
        check(epoch>1 or field==control['fields'][KEY],'Unpaired global warmup')
        full.blend(average,model,epoch)
        order_hash=object_sha256(order)
        log(root,'coverage',epoch=epoch,step=epoch*STEPS,n=pos,order=order_hash,field=field,tail=tail)
        metrics,arr=evaluate(epoch)
        check(epoch>1 or metrics==control['arms'][KEY]['metrics'],'Warmup is not the reference model')
        better,row=full.update(status,epoch,metrics)
        weights=digest_state(average.state_dict())
        key='adapt_'+str(epoch)
        archive=atomic_npz(root/(key+'.npz'),**arr)
        entry=dict(epoch=epoch,order=order_hash,metrics=metrics,row=row,new_best=better,weights=weights,
                   predictions=archive,field=field,tail=tail)
        if better or row['passed']:
            p=root/(key+'.pth')
            atomic(p,dict(identity=m['identity'],epoch=epoch,model=average.state_dict(),weights=weights,
                          predictions=archive,tau=m['tau']))
            entry['checkpoint']=file_sha256(p)
        history.append(entry)
        log(root,'selection',**row,best=status['best'],stop=status['stop'],stale=status['stale'])
        epoch+=1
        offset=0
        save(epoch,offset)
    check(status['best'] and status['stop'],'Early termination')
    selected={status['best']['epoch']}|{h['epoch'] for h in history if h['row']['passed'] and h['epoch']>=2}
    files,checkpoints={},{}
    for ep in sorted(selected):
        key='adapt_'+str(ep)
        rec=history[ep-1]
        ckpt=root/(key+'.pth')
        npz=root/(key+'.npz')
        check(file_sha256(ckpt)==rec['checkpoint'] and file_sha256(npz)==rec['predictions'],'Best digest')
        ck=load(ckpt)
        check(ck['identity']==m['identity'] and ck['tau']==m['tau'] and ck['epoch']==ep and
              ck['predictions']==rec['predictions'],'Best provenance')
        average.load_state_dict(ck['model'])
        full.check_binding({KEY:average['net']})
        score,arr=evaluate(ep,True)
        check(digest_state(average.state_dict())==ck['weights']==rec['weights'],'Best model changed')
        with np.load(npz,allow_pickle=False) as old:
            check(score==rec['metrics'] and set(old.files)==set(arr) and all(np.array_equal(old[k],v) for k,v in arr.items()),
                  'RGB replay mismatch')
        files[key]=rec['predictions']
        checkpoints[key]=rec['checkpoint']
        log(root,'verified',epoch=ep,n=4572,exact=True,weights=rec['weights'])
    check(digest_state(public.state_dict())==m['public'],'Frozen reference changed')
    atomic(root/'COMPLETE.json',dict(identity=m['identity'],test=True,independent_test=False,exact=True,files=files,
        status=status,history=history,steps=len(history)*STEPS,checkpoints=checkpoints,last=file_sha256(last)))
    log(root,'complete',n=4572,steps=len(history)*STEPS,status=status)


if __name__=='__main__':
    import msvcrt
    parser=argparse.ArgumentParser()
    for k in ('root','source','exchange','addon','joint','saturation','full'):
        parser.add_argument('--'+k,required=True,type=Path)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--warmup',type=Path)
    args=vars(parser.parse_args())
    root,resume,warmup=args.pop('root'),args.pop('resume'),args.pop('warmup')
    root.mkdir(exist_ok=resume)
    with (root/'lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            run(root,args,resume,warmup)
        except Exception as exc:
            from fate_oia.engine.ci26_base import log
            log(root,'failed',error=type(exc).__name__,message=str(exc)[:550])
            raise
