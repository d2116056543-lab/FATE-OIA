"""Single RGB witness head, fresh task weights; development-test selection, not a blind score."""
import argparse
import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

import ci29_parent as parent
import ci30_audit as audit
import ci30_predicate as dec
import ci33_axis as axis
import ci33_witness as method
from ci33_moments import grammar
from ci33_trial import encode
from ci29_parent import read,sha,check,SEED

STEPS=537
LIMIT=12
FLOOR=.4849884497108696
TARGET=.76
PLAN=dict(method.PLAN,epochs=LIMIT,average='epoch 2 onward',patience=5,selection='action after reason floor, then reason',
          floor=FLOOR,target=TARGET,lr_schedule='CI28 cosine to epoch 4, then 0.000075',
          prediction='one checkpoint, paired local witnesses, both messages and longitudinal KL',development_test=True)


def priority(scores):
    a,_,r,_=scores
    return (1,a,r) if r>=FLOOR else (0,min(a-TARGET,r-FLOOR),a+r)


def make_net(mod,prior,freq):
    base=mod.addon.build(mod.exchange,None,torch.tensor(prior,dtype=torch.float32),
                         torch.tensor(freq,dtype=torch.float32),mod.source.polarities())['route']['field']
    # Mirror the pilot initialization stream, without loading any trained task checkpoint.
    initial=mod.reader.build(base,mod.bass)
    return nn.ModuleDict({'field':initial['field'],'detail':method.Witness()})


def prepare():
    from fate_oia.engine.ci26_base import digest_state,object_sha256,seed_all
    from fate_oia.engine.ci27_data import data,load_plan
    from fate_oia.engine.train_ci26 import source_id
    cfg,opt,ds,test=data();cfg['data']['prefetch_factor']=2
    base=read(Path('../ci28_splitread01/manifest.json'))
    check(base['identity']==parent.TASK==object_sha256({k:v for k,v in base.items() if k!='identity'}) and
          source_id()==base['source'],'Source or protocol mismatch')
    mod=parent.modules(base);scan=Path('../ci27_scan01/data.json')
    check(sha(scan)==base['scan'],'Split fingerprint')
    groups,_=load_plan(scan,ds);train=[v.file_name for v in ds.samples];names=[v.file_name for v in test.samples]
    check(len(set(train))==len(ds)==16082 and len(set(names))==len(test)==4572 and not set(train)&set(names),'RGB split')
    tau=np.array(base['tau']);check(np.array_equal(tau,mod.full.threshold(Path('../ci28_demand02/cal.npz'))),'Cutoffs')
    labels=np.asarray([s.action+s.reason for s in ds.samples],bool)
    prior=((labels.sum(0)+1)/(len(ds)+2)).astype('float32')
    counts=np.bincount(labels[:,:4]@(1<<np.arange(4)),minlength=16)+1
    freq=counts/counts.sum();rules=grammar(labels)[:2]
    backbone=mod.trunk.RegSmall(Path('../dinov2_vits14_reg4_pretrain.pth')).cuda().eval()
    check(digest_state(backbone.state_dict())==base['public'] and not any(t.requires_grad for t in backbone.parameters()),'Trunk')
    seed_all(SEED);net=make_net(mod,prior,freq).cuda()
    m=dict(plan=PLAN,seed=SEED,fit=len(ds),development=len(test),public=base['public'],task_init='fresh',
           tau=tau.tolist(),prior=prior.tolist(),freq=freq.tolist(),groups=rules,scan=base['scan'],owners=method.OWNER,
           feature_cache=False,independent_test=False,models=1,views=2,initial=digest_state(net.state_dict()),
           params=sum(v.numel() for v in net.parameters() if v.requires_grad),base=base['identity'],
           training_names=object_sha256(train),test_names=object_sha256(names),training_labels=object_sha256(labels.tolist()),
           scripts={f.name:sha(f) for f in sorted(Path(__file__).parent.glob('*.py'))})
    m['identity']=object_sha256(m)
    return SimpleNamespace(net=net,mod=mod,backbone=backbone,cfg=cfg,opt=opt,ds=ds,test=test,tau=tau,names=names,
                           g=np.unique(groups,return_inverse=True)[1].reshape(-1),meta=m)


def readout(net,m):
    f=net['field'];edges=(f.signs*torch.nn.functional.softplus(f.factor)).detach().cpu().numpy()
    return dict(edges=edges.tolist(),groups=m['groups'],prior=m['prior'],tau=m['tau'],reflect=dec.PI.tolist(),mirror=.25)


@torch.no_grad()
def evaluate(root,p,loader,net,epoch,replay=False):
    from fate_oia.engine.ci26_base import log,truth
    from fate_oia.engine.train_ci26 import check_batch_names
    pos=0;net.eval();recs={}
    for b in loader.order(list(range(len(p.test)))):
        n=check_batch_names([b],p.names,pos);raw=encode(p,b['image'].cuda(non_blocking=True))
        if epoch>1:
            q=method.predict(p.mod,net,raw,'paired')[1]['z']
        else:q=net['field'](raw)['z']
        values={'z':q[:n],'flip':q[n:],'y':truth(b).bool()}
        if replay:
            for k in ('misroute','pooled','no_cond','no_visual'):
                v=method.predict(p.mod,net,raw,'paired',k)[1]['z'];values[k]=torch.stack(v.chunk(2),1)
        for k,v in values.items():recs.setdefault(k,[]).append(v.cpu().numpy())
        pos+=n;del raw
        if pos%1500==0 or pos==4572:log(root,'eval',epoch=epoch,n=pos,replay=replay)
    a={k:np.concatenate(v) for k,v in recs.items()}
    check(pos==4572 and np.array_equal(a['y'],np.asarray([s.action+s.reason for s in p.test.samples],bool)),'Evaluation order')
    spec=readout(net,p.meta);out=axis.read(a['z'],a['flip'],spec)
    check(np.isfinite(out).all(),'Nonfinite logits');prob=dec.sigmoid(out);bits=prob>=p.tau
    before=axis.read(a['z'],a['flip'],spec,'off');control=dec.sigmoid(before)
    check(np.array_equal(out[:,:4],before[:,:4]),'Reason projection changed action')
    metrics=audit.evaluate(a['y'],bits,prob,bits)['f1']
    a.update(names=np.array(p.names),pred=bits,tau=p.tau,edges=np.array(spec['edges']))
    return metrics,a,spec,audit.evaluate(a['y'],control>=p.tau,control,bits)['f1']


def step(p,net,opt,b,group,t,probe=False):
    from fate_oia.engine.ci26_base import truth
    lr=p.mod.full.learning_rate(t,STEPS);opt.param_groups[0]['lr']=lr;opt.zero_grad(set_to_none=True)
    y=truth(b).cuda();y=torch.cat((y,y[:,method.dual.FLIP]))
    raw=encode(p,b['image'].cuda(non_blocking=True));g=torch.as_tensor(group,device='cuda').repeat(2)
    loss,diag,counts=method.objective(p,net,raw,y,g,'paired',t>STEPS,probe)
    loss.backward();f=net['field'];r=[*f.r.parameters(),f.bias];skip={id(a) for a in r}
    blocks=[[a for a in f.parameters() if id(a) not in skip],r]
    if t>STEPS:blocks.append(list(net['detail'].parameters()))
    norms=[nn.utils.clip_grad_norm_(block,1.,error_if_nonfinite=True) for block in blocks]
    opt.step();return loss.detach(),lr,torch.stack(norms),diag,counts


def run(root,resume):
    from fate_oia.engine.ci26_base import OrderedImages,atomic,log,load,digest_state,object_sha256
    from fate_oia.engine.train_ci26 import verify_space,shuffled,check_batch_names
    from fate_oia.engine.ci27_replay import atomic_npz
    check(not (root/'COMPLETE.json').exists(),'Already complete')
    p=prepare();net=p.net;m=p.meta;average=copy.deepcopy(net).requires_grad_(False).eval()
    loader=OrderedImages(p.ds,p.cfg,30,4,SEED);val=OrderedImages(p.test,p.cfg,30,3,SEED+1)
    def optimizer(h):return torch.optim.AdamW(h.parameters(),lr=PLAN['lr'],weight_decay=PLAN['wd'])
    opt=optimizer(net);last=root/'last.pth';epoch=1;offset=0;best=None;stale=0;history=[]
    pairs=torch.zeros(25,device='cuda',dtype=torch.float64)
    if resume and (root/'manifest.json').exists():check(read(root/'manifest.json')==m,'Protocol drift')
    else:atomic(root/'manifest.json',m)
    if resume and last.exists():
        ck=load(last);check(ck['identity']==m['identity'],'Wrong journal')
        epoch,offset,best,stale,history=[ck[k] for k in ('epoch','offset','best','stale','history')]
        check(len(history)==epoch-1 and 0<=offset<=STEPS,'Partial journal')
        net.load_state_dict(ck['model']);average.load_state_dict(ck['avg']);opt.load_state_dict(ck['opt'])
        pairs.copy_(ck['pairs']);del ck;log(root,'resume',epoch=epoch,offset=offset)
    else:
        log(root,'init',identity=m['identity'],free_mib=verify_space(root,p.opt),fit=m['fit'],params=m['params'])
        sample=next(iter(loader.order(list(range(30)))))
        tmp=copy.deepcopy(net);_,_,_,diag,_=step(p,tmp,optimizer(tmp),sample,p.g[:30],STEPS+1,True)
        del tmp;check(digest_state(net.state_dict())==m['initial'],'Initialization contaminated')
        atomic(root/'preflight.json',diag);log(root,'preflight',gradient=diag['action_from_witness'],error=diag['max_error'])
    def save(ep,j):
        verify_space(root,p.opt)
        atomic(last,dict(identity=m['identity'],epoch=ep,offset=j,model=net.state_dict(),avg=average.state_dict(),
                         opt=opt.state_dict(),history=history,best=best,stale=stale,pairs=pairs))
    while epoch<=LIMIT and stale<5:
        order=shuffled(range(16082),SEED+epoch);names=[p.ds.samples[i].file_name for i in order]
        check(len(set(order))==16082,'Incomplete epoch');pos=min(16082,offset*30);net.train()
        if pos<16082:
            for j,b in enumerate(loader.order(order[pos:]),offset):
                n=check_batch_names([b],names,pos);t=(epoch-1)*STEPS+j+1
                loss,lr,norm,diag,c=step(p,net,opt,b,p.g[order[pos:pos+n]],t,t==STEPS+1)
                if diag:atomic(root/'gradients.json',diag)
                if c is not None:pairs+=c
                pos+=n
                if not j or (j+1)%100==0 or pos==16082:
                    log(root,'update',epoch=epoch,n=pos,step=t,lr=lr,local=epoch>1,objective=float(loss),
                        norms=norm.tolist(),peak_mib=torch.cuda.max_memory_reserved()//2**20)
                    save(epoch,j+1)
        check(pos==16082 and digest_state(p.backbone.state_dict())==m['public'],'Coverage or trunk drift')
        p.mod.full.blend(average,net,epoch)
        log(root,'coverage',epoch=epoch,n=pos,step=epoch*STEPS,order=object_sha256(order),min_pairs=float(pairs.min()))
        scores,a,spec,old=evaluate(root,p,val,average,epoch);key='epoch_%02d'%epoch
        record=dict(epoch=epoch,scores=scores,without_kl=old,order=object_sha256(order),n=pos,weights=digest_state(average.state_dict()),
                    pred=atomic_npz(root/(key+'.npz'),**a),pass_target=scores[0]>=TARGET and scores[2]>=FLOOR)
        better=epoch>1 and (best is None or priority(scores)>priority(best['scores']))
        if better:
            fn=root/(key+'.pth');atomic(fn,dict(epoch=epoch,identity=m['identity'],model=average.state_dict(),
                                            weights=record['weights'],pred=record['pred'],spec=spec))
            record['checkpoint']=sha(fn);best=record;stale=0
        elif epoch>1:stale+=1
        history.append(record);save(epoch+1,0)
        log(root,'scores',epoch=epoch,scores=scores,without_kl=old,better=better,stale=stale,
            best=best['epoch'] if best else None,pass_target=record['pass_target'])
        epoch+=1;offset=0
    ep=best['epoch'];key='epoch_%02d'%ep;path=root/(key+'.pth');npz=root/(key+'.npz')
    check(sha(path)==best['checkpoint'] and sha(npz)==best['pred'] and pairs.min()>0,'Best provenance')
    state=load(path);average.load_state_dict(state['model']);scores,a,spec,old=evaluate(root,p,val,average,ep,True)
    check(best['weights']==digest_state(average.state_dict()) and state['spec']==spec and scores==best['scores'],'Head drift')
    with np.load(npz,allow_pickle=False) as f:check(all(np.array_equal(a[k],f[k]) for k in f.files),'Replay mismatch')
    check(digest_state(p.backbone.state_dict())==m['public'] and all(t.grad is None for t in p.backbone.parameters()),'Trunk drift')
    atomic(root/'decoder.json',spec)
    files={k:sha(root/k) for k in ('decoder.json','preflight.json','gradients.json',key+'.pth',key+'.npz')}
    files['replay.npz']=atomic_npz(root/'replay.npz',**a)
    atomic(root/'COMPLETE.json',dict(identity=m['identity'],exact=True,n=4572,bits=114300,scores=scores,best=best,
             epochs=len(history),steps=len(history)*STEPS,history=history,stale=stale,files=files,independent_test=False))
    log(root,'complete',epoch=ep,n=4572,epochs=len(history),scores=scores,pass_target=best['pass_target'])


if __name__=='__main__':
    import msvcrt
    from fate_oia.engine.ci26_base import log
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--resume',action='store_true')
    args=ap.parse_args();args.root.mkdir(exist_ok=args.resume)
    with (args.root/'lock').open('a+b') as lock:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:run(**vars(args))
        except Exception as e:
            log(args.root,'failed',error=type(e).__name__,message=str(e)[:480]);raise
        finally:
            lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)
