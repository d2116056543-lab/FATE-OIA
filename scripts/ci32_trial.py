"""Attached paired learning: route using traffic maps, carry only RGB token content."""
import argparse
import copy
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
import ci29_parent as parent
import ci30_audit as audit
import ci30_predicate as layer
import ci32_ground as ground
import ci32_route as route
from ci29_parent import SEED, check, sha, read


def setup(mode,source,route=route):
    from fate_oia.engine.ci26_base import digest_state,object_sha256,seed_all
    p=parent.prepare(mode)
    if getattr(route,'OIA_ONLY',False):
        check(source is None,'No extra supervision for the role reader')
        spatial=nn.ModuleDict(); end={'model':None}
    else:
        check(source is not None,'Spatial model required')
        end=read(source/'COMPLETE.json'); ck=source/'ground.pth'
        check(sha(ck)==end['model'] and sha(source/'membership.json')==end['membership'],'Spatial model')
        state=torch.load(ck,map_location='cpu',weights_only=True)
        cfg=state['meta']
        check(cfg['identity']==end['identity'] and cfg['script']==sha(Path(ground.__file__)) and
              state['epoch']==cfg['epochs'] and cfg['parent']==p.ck and cfg['public']==p.public,'Training identity')
        spatial=nn.ModuleDict({k:ground.Ground() for k in ('real','displaced')})
        spatial.load_state_dict(state['state']);spatial.requires_grad_(False).cuda().eval()
    seed_all(SEED)
    a=route.Route()
    nets=nn.ModuleDict({k:copy.deepcopy(a) for k in route.TRAIN}).cuda()
    field=p.net['field']
    meta=dict(mode=mode,parent=p.ck,public=p.public,ground=end['model'],tau=p.tau.tolist(),seed=SEED,
              train_n=len(p.fit),outer_n=len(p.outer),train_sha=object_sha256(p.fit),outer_sha=object_sha256(p.outer),
              epochs=route.EPOCHS,batch=30,lr=route.LR,wd=.03,single_model=True,feature_cache=False,
              edges=(field.signs*torch.nn.functional.softplus(field.factor)).tolist(),prior=field.prior.tolist(),
              frozen=digest_state(p.net.state_dict()),maps=digest_state(spatial.state_dict()),
              init=digest_state(a.state_dict()),trainable=sum(u.numel() for u in a.parameters()),
              source={q.name:sha(q) for q in sorted(Path(__file__).parent.glob('*.py'))},
              train_arms=list(route.TRAIN),reader=route.__name__,primary='real',independent_test=False)
    check(all(digest_state(h.state_dict())==meta['init'] for h in nets.values()),'Unequal initial weights')
    meta['identity']=object_sha256(meta)
    return p,spatial,nets,meta


def train(root,p,spatial,nets,meta,route=route):
    from fate_oia.engine.ci26_base import OrderedImages,atomic,log,truth,object_sha256,digest_state
    from fate_oia.engine.train_ci26 import check_batch_names,shuffled,verify_space
    opt=torch.optim.AdamW(nets.parameters(),lr=route.LR,weight_decay=.03)
    loader=OrderedImages(p.ds,p.cfg,30,4,SEED)
    total=route.EPOCHS*math.ceil(len(p.fit)/30); t=0
    for ep in range(1,route.EPOCHS+1):
        order=shuffled(p.fit,SEED+ep); names=[p.ds.samples[i].file_name for i in order];pos=0
        check(len(set(order))==len(order)==len(p.fit),'Train coverage')
        for batch in loader.order(order):
            size=check_batch_names([batch],names,pos);t+=1
            lr=route.LR*min(t/30.,1.)*(.56+.44*math.cos(math.pi*t/total));opt.param_groups[0]['lr']=lr
            opt.zero_grad(set_to_none=True)
            rgb=batch['image'].cuda(non_blocking=True); y=truth(batch).cuda()
            raw,_,z=parent.encode(p,rgb)
            guide=route.guide(raw,spatial)
            if hasattr(route,'prepare_loss'):
                route.prepare_loss(guide,z,meta,names[pos:pos+size])
                guide['progress']=t/total
            losses=[]; norms=[]
            for key,h in nets.items():
                loss=route.objective(h,raw,z,y,guide,key)
                loss.backward();losses.append(float(loss.detach()))
                norms.append(float(nn.utils.clip_grad_norm_(h.parameters(),1.,error_if_nonfinite=True)))
            if t==1:
                grad={k:float(v.grad.norm()) if v.grad is not None else 0. for k,v in nets.named_parameters()}
                check(all(v.grad is None for net in (p.net,spatial,p.backbone) for v in net.parameters()),'Frozen gradient')
                check(all(grad[k+'.'+name]>0 for k in route.TRAIN for name in route.PROBES),'Untrained path')
                atomic(root/'gradients.json',grad)
            opt.step();pos+=size
            if t==1: check(all(digest_state(v.state_dict())!=meta['init'] for v in nets.values()),'No update')
            if t==1 or t%75==0 or pos==len(order):
                log(root,'update',epoch=ep,n=pos,step=t,loss=losses,norm=norms,lr=lr,
                    peak_mib=torch.cuda.max_memory_reserved()//2**20)
            del raw,guide,z,loss
        check(pos==len(order),'Partial epoch')
        verify_space(root,p.opt)
        atomic(root/'reader.pth',dict(identity=meta['identity'],step=t,arms=nets.state_dict()))
        log(root,'coverage',epoch=ep,n=pos,order=object_sha256(order))
    ck=torch.load(root/'reader.pth',map_location='cpu',weights_only=True)
    check(ck['step']==total==t and ck['identity']==meta['identity'] and
          digest_state(ck['arms'])==digest_state(nets.state_dict()),'Reader commit')
    nets.load_state_dict(ck['arms'])
    return t


@torch.no_grad()
def evaluate(root,p,spatial,nets,meta,route=route):
    from fate_oia.engine.ci26_base import OrderedImages,log,truth,console
    from fate_oia.engine.train_ci26 import check_batch_names
    from fate_oia.engine.ci27_replay import atomic_npz
    nets.eval();pos=0;rows={}
    loader=OrderedImages(p.eval_ds,p.cfg,30,3,SEED+1)
    path=Path('../ci29_single_pilot01/outer.npz' if p.mode=='pilot' else '../ci29_single_full01/development.npz')
    with np.load(path,allow_pickle=False) as f:
        check(p.names==f['names'].tolist() and np.array_equal(p.y,f['y']),'Order')
        ref=(f['z'],f['flip'])
    for batch in loader.order(p.outer):
        n=check_batch_names([batch],p.names,pos);sl=slice(pos,pos+n)
        check(np.array_equal(p.y[sl],truth(batch).numpy()),'Targets changed')
        rgb=batch['image'].cuda(non_blocking=True);views=[];native=[]
        for i,image in enumerate((rgb,rgb.flip(-1))):
            raw,_,z=parent.encode(p,image)
            native.append(z.cpu().numpy())
            check(np.array_equal(native[-1],ref[i][sl]),'Parent replay changed')
            out=route.intervene(nets,raw,z,spatial)
            views.append({k:v.cpu().numpy() for k,v in out.items()})
            del raw,out
        result=route.decode(native,views,meta)
        check(np.array_equal(result['baseline'],result['off']),'Zero update')
        for k,v in result.items(): rows.setdefault(k,[]).append(v)
        pos+=n
        if pos==n or pos%900==0 or pos==len(p.outer): log(root,'checked',n=pos)
    check(pos==len(p.outer),'Incomplete evaluation')
    z={k:np.concatenate(v) for k,v in rows.items()}
    check(all(np.isfinite(v).all() and v.shape==(pos,25) for v in z.values()),'Invalid decisions')
    y=p.y.astype(bool); before=layer.sigmoid(z['baseline'])>=p.tau
    expected=.7454267828339303 if p.mode=='pilot' else .752482
    pred={k:layer.sigmoid(v)>=p.tau for k,v in z.items()}
    table={k:audit.evaluate(y,pred[k],layer.sigmoid(v),before) for k,v in z.items()}
    check(abs(table['baseline']['f1'][0]-expected)<5.e-7,'Wrong base')
    for k,v in table.items():
        console(k,np.round(v['f1'],6),np.round(v['mAP'],6),v['equal_tp'],v['corrected'],v['harmed'])
    keys=list(z);check(keys[0]=='baseline','Missing anchor')
    groups=np.array([s.split('_')[0] for s in p.names])
    cis=audit.bootstrap(y,[pred[k] for k in keys],groups,4000)
    for k,ci in zip(keys[1:],cis): table[k]['delta_ci']=ci
    for k in getattr(route,'CONTROLS',('plain','displaced','swap','fixed')):
        table[k]['real_minus_control_ci']=audit.bootstrap(y,[pred[k],pred['real']],groups,4000)[0]
    digest=atomic_npz(root/'pred.npz',names=np.array(p.names),y=y,tau=p.tau,**z)
    packed={k:np.packbits(v^before,axis=1) for k,v in pred.items()}
    proof=atomic_npz(root/'edits.npz',**packed)
    return table,digest,proof


def run(root,source,mode,interface=False,roles=False):
    from fate_oia.engine.ci26_base import atomic,log,digest_state
    from fate_oia.engine.train_ci26 import verify_space
    root.mkdir(exist_ok=False)
    if roles:
        import ci32_roles as method
    elif interface:
        import ci32_interface as method
    else:
        method=route
    p,spatial,nets,meta=setup(mode,source,method)
    atomic(root/'manifest.json',meta)
    log(root,'start',fit=len(p.fit),params=meta['trainable'],free=verify_space(root,p.opt))
    method.smoke(nets['real'])
    steps=train(root,p,spatial,nets,meta,method)
    table,digest,proof=evaluate(root,p,spatial,nets,meta,method)
    check(all(digest_state(v.state_dict())==meta[k] for v,k in
              [(p.net,'frozen'),(spatial,'maps'),(p.backbone,'public')]),'Frozen drift')
    atomic(root/'COMPLETE.json',dict(identity=meta['identity'],exact=True,steps=steps,n=len(p.outer),
           scores=table,files={'pred.npz':digest,'edits.npz':proof,'reader.pth':sha(root/'reader.pth'),
                               'gradients.json':sha(root/'gradients.json')}))
    log(root,'complete',n=len(p.outer),primary=table['real']['f1'],proof=proof)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',required=True,type=Path);ap.add_argument('--source',type=Path)
    ap.add_argument('--mode',choices=['pilot','full'],required=True)
    group=ap.add_mutually_exclusive_group()
    group.add_argument('--interface',action='store_true')
    group.add_argument('--roles',action='store_true')
    run(**vars(ap.parse_args()))
