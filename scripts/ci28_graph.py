"""Local redundancy precondition on the 1,312 calibration frames, before trial arms."""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


@torch.no_grad()
def graph(raw):
    u=raw.mean(2).reshape(len(raw),144,3,384)
    unit=F.normalize(u-u.mean(1,keepdim=True),dim=-1,eps=1.e-6).flatten(2)
    cos=(unit@unit.transpose(1,2)/3.).clamp(0.,1.)
    t=torch.arange(144,device=raw.device)
    pos=torch.stack([t//16,t%16],1)
    dist=(pos[:,None]-pos[None,:]).square().sum(-1)
    return cos.square()*torch.exp(-dist/18.)*(dist!=0)


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def module(p,k):
    spec=importlib.util.spec_from_file_location(k,p)
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


@torch.no_grad()
def run(root,paths):
    from fate_oia.engine.ci26_base import OrderedImages,atomic,digest_state,file_sha256,load,log,object_sha256,truth
    from fate_oia.engine.ci27_replay import atomic_npz
    from fate_oia.engine.train_ci26 import check_batch_names,verify_space
    parent=Path('../ci28_bass01')
    b=module(paths.pop('bass'),'bass')
    m,e=[b.read(parent/k) for k in ('manifest.json','COMPLETE.json')]
    require(m['identity']==e['identity']=='4b49591e53bc7013830e273217ebc5fe8f175bee4bae1f195f36a6aaa82bcbfa' and
            m['script']==file_sha256(Path(b.__file__)) and e['steps']==1556 and not e['test'] and
            file_sha256(parent/'last.pth')==e['checkpoint']=='89daeb820e76f5e4f9139507257819aabc804583861e15447186146fc9e3543e'
            and m['modules']=={k:file_sha256(v) for k,v in paths.items()} and
            file_sha256(parent/'cal.npz')==e['files']['cal'],'Reference changed')
    helper=module(paths.pop('scout'),'scout')
    paths.pop('full')
    st=module(paths.pop('saturation'),'stable')
    _,tm,_,_,parts,cfg,opt,ds,backbone,_,groups,_,cal,_=helper.context(paths)
    d,ex,ref,_=parts
    verify_space(root,opt)
    nets,_=b.build(d,ex,ref,st,b.read(Path('../ci28_exchange01/manifest.json')),'cuda')
    ck=load(parent/'last.pth')
    require(ck['identity']==e['identity'] and ck['step']==1556 and digest_state(ck['nets'])==e['weights'],'Weights')
    nets.load_state_dict(ck['nets']); nets.eval().requires_grad_(False)
    del ck
    record=dict(script=file_sha256(Path(__file__)),source=tm['source'],scan=tm['scan'],parent=e['identity'],
                weights=e['weights'],checkpoint=e['checkpoint'],backbone=tm['backbone'],split=tm['split'],
                threshold=.10,warning=.72,tag='cal',seed=b.SEED,batch=30,test=False,feature_cache=False)
    record['identity']=object_sha256(record)
    atomic(root/'manifest.json',record)
    log(root,'init',identity=record['identity'])
    loader=OrderedImages(ds,cfg,30,4,b.SEED)
    head=nets['fixed']
    names=[ds.samples[i].file_name for i in cal]
    pos,rows=0,{}
    for batch in loader.order(cal):
        n=check_batch_names([batch],names,pos)
        raw=backbone(batch['image'].cuda(non_blocking=True),ref)['reg12']
        x=nets['old']['field'](raw)
        g,v=head(raw,x['z'],'fixed')
        z=head.predict(d,x,g,v,'fixed')['z']
        u=head.a.aggregate(g[:,:4],v[:,:4],'fixed')
        r=graph(raw)
        require(not r.diagonal(dim1=1,dim2=2).any() and r.max()<=1. and r.min()>=0 and
                torch.allclose(r,r.transpose(1,2),atol=1.e-6),'Invalid graph')
        def ratio(a):
            return 1.-(a/(1.+a@r)).sum(-1)/a.sum(-1)
        data=dict(global_z=x['z'],fixed=z,y=truth(batch).bool(),u=u,original=ratio(g),
                  shuffled=ratio(b.permute(g,b.SEED+991+pos)))
        for k,q in data.items():
            rows.setdefault(k,[]).append(q.cpu().numpy())
        pos+=n
        if pos%600==0 or pos==len(cal):
            log(root,'eval',n=pos,tag='cal')
    arr={k:np.concatenate(v) for k,v in rows.items()}
    arr.update(names=np.array(names),idx=np.array(cal),group=groups[cal])
    with np.load(parent/'cal.npz',allow_pickle=False) as old:
        require(pos==len(cal)==1312 and all(np.array_equal(arr[k],old[k]) for k in
                ('idx','names','group','y','global_z','fixed')),'Control mismatch')
    require(digest_state(nets.state_dict())==e['weights'] and digest_state(backbone.state_dict())==tm['backbone'],
            'Weight drift')
    files=dict(cal=atomic_npz(root/'cal.npz',**arr))
    log(root,'paired',tag='cal',n=pos,exact=True,rho=arr['original'][:,:4].mean(0,dtype=float).tolist())
    atomic(root/'COMPLETE.json',dict(identity=record['identity'],files=files,n=pos,steps=0,exact=True,test=False))
    log(root,'complete',n=pos,steps=0)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for k in ('root','source','exchange','addon','trunk','scout','saturation','full','bass'):
        parser.add_argument('--'+k,type=Path,required=True)
    args=vars(parser.parse_args())
    root=args.pop('root')
    root.mkdir(exist_ok=False)
    try:
        run(root,args)
    except Exception as exc:
        from fate_oia.engine.ci26_base import log
        log(root,'failed',error=type(exc).__name__,message=str(exc)[:550])
        raise
