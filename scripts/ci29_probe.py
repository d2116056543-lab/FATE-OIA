"""Estimate transferable teacher information using training images only and two streaming passes."""
import argparse
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import torch
import ci29_parent as parent
import ci29_fold as fold
from ci29_parent import read,sha,check,SEED
from ci29_transport import Moments,split,apply,exchange,summary
from ci29_margin import combine


def teacher(p):
    home=Path('F:/FATE_Drive_runs/vetra_replay_from_scratch_v2_full_20260819_retry1/stage_c')
    archive=home/'tta_outputs.pt'; decoder=home/'deploy_final_train_only/vetra_from_scratch_deploy.pth'
    check(sha(archive)=='baa11ea8ee3a7daf3cb201e1293a9b4a3931f81a4697bd1ef1800b93325b6903' and
          sha(decoder)=='11bf799c83750612cea1b089b548371a5c5af673af474b8a73124e80dac9d821','Old teacher')
    views,d=[torch.load(q,map_location='cpu',weights_only=True) for q in (archive,decoder)]
    rows=[]; names=[]
    for k in ('train_calib','train_audit'):
        a=views['original'][k];f=views['flip'][k]
        check(a['file_name']==f['file_name'],'Training mirror order')
        names.extend(a['file_name'])
        u=torch.cat([a['action_final'],a['reason_final']],1).float()
        v=f['action_final'][:,[0,1,3,2]].float()
        x=combine(torch.zeros_like(u),torch.zeros_like(v),u,v,p.tau,d)
        t=x['legacy_prob'].logit(eps=1.e-12)-torch.cat([d['action_thresholds'],d['reason_thresholds']]).double().logit()
        rows.append((torch.cat([a['action_target'],a['reason_target']],1).bool().numpy(),t.numpy()))
    idx={s.file_name:i for i,s in enumerate(p.ds.samples)}
    check(len(idx)==16082 and len(set(names))==len(names)==2632,'Bad training join')
    ids=[idx[n] for n in names]
    y,t=[np.concatenate(v) for v in zip(*rows)]
    check(np.array_equal(y,np.asarray([p.ds.samples[i].action+p.ds.samples[i].reason for i in ids])),'Wrong labels')
    return names,ids,y,t


def setup():
    from fate_oia.engine.ci26_base import digest_state,load,object_sha256
    from fate_oia.engine.ci27_data import data,load_plan
    from fate_oia.engine.train_ci26 import source_id
    m=read(Path('../ci28_splitread01/manifest.json'));mod=parent.modules(m)
    check(m['identity']==parent.TASK==object_sha256({k:v for k,v in m.items() if k!='identity'}) and
          source_id()==m['source'],'Dataset source mismatch')
    cfg,opt,ds,_=data();cfg['data']['prefetch_factor']=2
    scan=Path('../ci27_scan01/data.json');check(sha(scan)==m['scan'],'Source groups')
    groups,_=load_plan(scan,ds);ids=list(range(len(ds)));f=fold.folds(groups,ids)
    model=mod.trunk.RegSmall(Path('../dinov2_vits14_reg4_pretrain.pth')).cuda().eval()
    check(digest_state(model.state_dict())==m['public'] and not any(v.requires_grad for v in model.parameters()),'Backbone')
    p=SimpleNamespace(ds=ds,cfg=cfg,backbone=model,groups=groups,fit=ids,mod=mod,tau=np.asarray(m['tau']),public=m['public'])
    head=fold.build(p,f);folder=Path('../ci29_fold_full01');end=read(folder/'COMPLETE.json')
    spec=read(folder/'manifest.json')
    check(end['identity']==spec['identity']=='2a247364c1e3c880242843d0136b4d9c8fb10eda16d0114f133fe7c196191896' and
          spec['fold_sha']==object_sha256(f.tolist()) and sha(folder/'resume.pth')==end['checkpoint'],'Invalid fold metadata')
    ck=load(folder/'resume.pth');head.load_state_dict(ck['model']);head.eval()
    check(digest_state(head.state_dict())==end['heads'] and ck['step']==1611,'Fold weights')
    return p,head,f


@torch.no_grad()
def run(root):
    from fate_oia.engine.ci26_base import OrderedImages,log,truth,atomic,object_sha256,digest_state
    from fate_oia.engine.ci27_replay import atomic_npz
    from fate_oia.engine.train_ci26 import check_batch_names
    p,heads,f=setup();names,ids,y,t=teacher(p)
    g=np.unique([p.groups[i] for i in ids],return_inverse=True)[1].ravel()
    split_id=split([p.groups[i] for i in ids]); perm,common=exchange(t,y,g,split_id)
    design=dict(n=len(g),groups=int(g.max()+1),parts=np.bincount(split_id).tolist(),unexchangeable=common,
                teacher='train_calib+train_audit, not held out from old calibration',base='3-epoch fold-held head with mirror',
                test=False,train_only=True,feature_cache=False,fold=object_sha256(split_id.tolist()),public=p.public,
                source={q.name:sha(q) for q in Path(__file__).parent.glob('ci29_*.py')},ridge=1.,alpha=.25,
                admission='R2>=.10 and mAP gain>=.0015 act or .0020 reasons with positive paired bounds vs baseline, truth and matched shuffle')
    atomic(root/'manifest.json',design);log(root,'start',**design)
    loader=OrderedImages(p.ds,p.cfg,30,3,SEED+1); moments=Moments(1536,'cuda'); base=[];mapped=[]
    b0=np.log(p.tau/(1-p.tau))
    for stage in range(2):
        pos=0
        for batch in loader.order(ids):
            n=check_batch_names([batch],names,pos);sl=slice(pos,pos+n)
            check(np.array_equal(truth(batch).numpy(),y[sl]),'Training truth')
            rgb=batch['image'].cuda(non_blocking=True); sf=torch.as_tensor(split_id[sl],device='cuda')
            raw=p.mod.driver.encode(p.backbone,rgb,p.mod.source); x=summary(raw)
            if stage==0:
                ix=torch.arange(n,device='cuda'); k=torch.as_tensor(f[ids[sl]],device='cuda')
                def scores(r):
                    return torch.stack([fold.score(p,h,r)[:,:25] for h in heads],1)[ix,k].cpu().numpy().astype(float)
                z=scores(raw);del raw
                mirror=scores(p.mod.driver.encode(p.backbone,rgb.flip(-1),p.mod.source))
                z[:,:4]=.75*z[:,:4]+.25*mirror[:,[0,1,3,2]];base.append(z)
                error=y[sl]-1/(1+np.exp(-z.clip(-80,80)))
                targets=np.c_[t[sl]-(z-b0),perm[sl]-(z-b0),error,4.*error]
                moments.add(x,sf,torch.as_tensor(targets,device='cuda'))
            else:
                del raw
                mapped.append(apply(x,sf,w).cpu().numpy())
            pos+=n
            if pos%900==0 or pos==len(ids):
                log(root,'rgb',stage=stage,n=pos)
        check(pos==len(ids),'Coverage')
        if stage==0:
            w=moments.solve();check(torch.isfinite(w).all(),'Ridge failed')
    z=np.concatenate(base);m=np.concatenate(mapped)
    check(digest_state(p.backbone.state_dict())==p.public and np.isfinite(m).all(),'Output')
    h=atomic_npz(root/'pred.npz',names=np.array(names),group=g,idx=np.array(ids),fold=split_id,y=y,tau=p.tau,
                 base=z,teacher=t,perm=perm,mapped=m)
    atomic(root/'COMPLETE.json',dict(n=len(ids),file=h,design=object_sha256(design)))
    log(root,'complete',n=len(ids),file=h)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--mode',choices=['pilot'])
    args=ap.parse_args();args.root.mkdir(exist_ok=False);run(args.root)
