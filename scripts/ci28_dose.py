"""Frozen within-head interventions on support, relative weights, and gate mass."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch


ID='4b49591e53bc7013830e273217ebc5fe8f175bee4bae1f195f36a6aaa82bcbfa'
CHECK='89daeb820e76f5e4f9139507257819aabc804583861e15447186146fc9e3543e'
DESIGN=dict(keys=['dynamic','dose','shape','support','top','fill','fixed','fixed_low','fixed_shape','equal','wrong'],
            k=16, match='per image and label before signed log1p; no fill except fill, top, fixed and equal',
            no_training=True, no_test=True, seed=282113)


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def module(src,key):
    spec=importlib.util.spec_from_file_location(key,src)
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def match(g,other):
    # Total gate mass is not the signed output magnitude after nonlinear aggregation.
    return g*(other.sum(-1,keepdim=True)/g.sum(-1,keepdim=True).clamp_min(1.e-12))


def changes(b,net,raw,z,seed):
    g,v=net(raw,z,'dynamic')
    f,w=net(raw,z,'fixed')
    require(torch.equal(v,w),'Value drift within head')
    active=g>0
    # The top-16 rule and the threshold use the identical score ordering.
    require(torch.equal((active&(f>0)).sum(-1),active.sum(-1).clamp_max(16)),'Order mismatch')
    # Recover sigmoid(score) on the original threshold support for shape-only control.
    score=[]
    for track in (net.a,net.r):
        h=track.features(raw,net.geo)
        q=track.query(z.detach().tanh()).reshape(len(raw),-1,48)
        a=q@track.key(h).transpose(1,2)/(48.**.5)
        score.append(torch.nn.functional.layer_norm(a,(144,)))
    smooth=torch.cat(score,1).sigmoid()
    require(torch.equal(f,smooth*(f>0)),'Reconstruction error')
    filled=torch.where(active.any(-1,keepdim=True),g,f)
    # Each successive step changes just one aspect: shape -> support -> scale/opening.
    gates=dict(dynamic=g,dose=match(g,f),shape=match(smooth*active,g),support=match(f,g),top=f,fill=filled,
               wrong=b.permute(g,seed))
    for k in ('shape','support','wrong'):
        require(torch.allclose(gates[k].sum(-1),g.sum(-1),rtol=2.e-5,atol=1.e-6),'Unmatched scale '+k)
    require(torch.equal(gates['dose']>0,active) and torch.equal(gates['shape']>0,active) and
            torch.equal(gates['support']>0,(f>0)&active.any(-1,keepdim=True)),'Changed support')
    return gates,v


@torch.no_grad()
def predict(b,d,nets,raw,seed):
    x=nets['old']['field'](raw)
    z=x['z']
    net=nets['dynamic']
    gates,v=changes(b,net,raw,z,seed)
    out={k:net.predict(d,x,g,v,'dynamic')['z'] for k,g in gates.items()}
    head=nets['fixed']
    f,val=head(raw,z,'fixed')
    g=gates['dynamic']
    # In the fixed-trained direction, transfer only the other arm's active count and gate mass.
    sm=[]
    for tr in (head.a,head.r):
        h=tr.features(raw,head.geo)
        q=tr.query(z.detach().tanh()).reshape(len(raw),-1,48)
        sm.append(torch.nn.functional.layer_norm(q@tr.key(h).transpose(1,2)/(48.**.5),(144,)))
    s=torch.cat(sm,1)
    rank=s.argsort(-1,descending=True).argsort(-1)
    support=s.sigmoid()*(rank<(g>0).sum(-1,keepdim=True))
    require(torch.equal((support>0).sum(-1),(g>0).sum(-1)),'Transferred count mismatch')
    other=dict(fixed=f,fixed_low=match(f,g),fixed_shape=match(support,g),equal=match((f>0).float(),f))
    for k,gate in other.items():
        out[k]=head.predict(d,x,gate,val,'fixed')['z']
    require(set(out)==set(DESIGN['keys']),'Missing contrasts')
    out.update(global_z=z,k=(g>0).sum(-1).byte(),mass=g.sum(-1),top_mass=gates['top'].sum(-1),
               fixed_mass=f.sum(-1),dose_mass=gates['dose'].sum(-1),low_mass=other['fixed_low'].sum(-1))
    return out


@torch.no_grad()
def run(root,paths):
    from fate_oia.engine.ci26_base import OrderedImages,atomic,digest_state,file_sha256,load,log,object_sha256,truth
    from fate_oia.engine.ci27_replay import atomic_npz
    from fate_oia.engine.train_ci26 import shuffled,check_batch_names,verify_space
    parent=Path('../ci28_bass01')
    b=module(paths.pop('bass'),'bass')
    m,end=[b.read(parent/k) for k in ('manifest.json','COMPLETE.json')]
    require(m['identity']==end['identity']==ID==object_sha256({k:v for k,v in m.items() if k!='identity'}) and
            file_sha256(Path(b.__file__))==m['script'] and end['steps']==1556 and not end['test'] and
            m['modules']=={k:file_sha256(v) for k,v in paths.items()} and
            file_sha256(parent/'last.pth')==end['checkpoint']==CHECK and
            all(file_sha256(parent/(k+'.npz'))==v for k,v in end['files'].items()),'Wrong source')
    helper=module(paths.pop('scout'),'scout')
    paths.pop('full')
    st=module(paths.pop('saturation'),'stable')
    _,tm,_,_,parts,cfg,opt,ds,backbone,_,groups,fit,cal,outer=helper.context(paths)
    verify_space(root,opt)
    d,ex,ref,_=parts
    nets,_=b.build(d,ex,ref,st,b.read(Path('../ci28_exchange01/manifest.json')),'cuda')
    ck=load(parent/'last.pth')
    require(ck['identity']==ID and ck['step']==1556 and digest_state(ck['nets'])==end['weights'],'Bad weights')
    nets.load_state_dict(ck['nets'])
    nets.eval().requires_grad_(False)
    del ck
    record=dict(script=file_sha256(Path(__file__)),source=tm['source'],scan=tm['scan'],split=tm['split'],
                backbone=tm['backbone'],weights=end['weights'],design=DESIGN,checkpoint=CHECK,parent=ID,
                test=False,feature_cache=False,batch=30)
    record['identity']=object_sha256(record)
    atomic(root/'manifest.json',record)
    log(root,'init',identity=record['identity'])
    loader=OrderedImages(ds,cfg,30,4,b.SEED)
    files={}
    for tag,idx in [('cal',cal),('seen',shuffled(fit,b.SEED+101)[:len(cal)]),('outer',outer)]:
        names=[ds.samples[i].file_name for i in idx]
        pos,rows=0,{}
        for batch in loader.order(idx):
            n=check_batch_names([batch],names,pos)
            raw=backbone(batch['image'].cuda(non_blocking=True),ref)['reg12']
            out=predict(b,d,nets,raw,b.SEED+991+pos)
            out['y']=truth(batch).bool()
            for k,v in out.items():
                rows.setdefault(k,[]).append(v.cpu().numpy())
            pos+=n
            if pos%900==0 or pos==len(idx):
                log(root,'eval',tag=tag,n=pos)
            del raw,out
        arr={k:np.concatenate(v) for k,v in rows.items()}
        arr.update(idx=np.array(idx),names=np.array(names),group=groups[idx])
        with np.load(parent/(tag+'.npz'),allow_pickle=False) as old:
            require(pos==len(idx) and all(np.array_equal(arr[k],old[k]) for k in
                ('idx','group','names','y','global_z','fixed','dynamic','fixed_mass')) and
                all(np.array_equal(arr[k],old[v]) for k,v in [('wrong','misplaced'),('k','dynamic_k'),
                ('mass','dynamic_mass')]),'Paired control failed on '+tag)
        files[tag]=atomic_npz(root/(tag+'.npz'),**arr)
        log(root,'paired',tag=tag,n=pos,exact=True)
    require(digest_state(nets.state_dict())==end['weights'] and digest_state(backbone.state_dict())==tm['backbone'],
            'Model changed')
    atomic(root/'COMPLETE.json',dict(identity=record['identity'],files=files,test=False,steps=0,exact=True,
                                     n=len(outer),weights=end['weights']))
    log(root,'complete',n=len(outer),steps=0)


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
