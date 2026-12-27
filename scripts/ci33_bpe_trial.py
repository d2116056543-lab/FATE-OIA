"""Attached frozen RGB pass for the within-address patch hypothesis."""
import argparse
from pathlib import Path
import numpy as np
import torch
import ci33_bpe as method
import ci33_null_trial as parent
import ci33_null_exact as exact
from ci29_parent import prepare, check, read, sha
from ci33_trial import encode
from fate_oia.engine.ci26_base import OrderedImages, atomic, digest_state, log, object_sha256, truth
from fate_oia.engine.ci27_replay import atomic_npz
from fate_oia.engine.train_ci26 import check_batch_names


@torch.no_grad()
def run(root,smoke):
    p=prepare('pilot');h,spec=exact.same_flags(p);plan=method.PLAN
    base=Path('..')/parent.PARENT
    check(sha(base/'pred.npz')==read(base/'COMPLETE.json')['files']['pred.npz'],'Parent')
    with np.load(base/'pred.npz',allow_pickle=False) as old:
        np.testing.assert_array_equal(old['names'],p.names);np.testing.assert_array_equal(old['y'],p.y)
        target=np.stack([old['paired_native'],old['paired_flip']],1)
    groups=np.asarray(p.groups);parts=[p.fit,p.cal,p.outer]
    check([len(a) for a in parts]==[11646,1312,3124] and not any(set(groups[a])&set(groups[b])
          for i,a in enumerate(parts) for b in parts[:i]),'Partition')
    meta=dict(plan=plan,parent=parent.IDENTITY,weight=parent.WEIGHT,public=p.public,spec=spec,
              source={f.name:sha(f) for f in sorted(Path(__file__).parent.glob('*.py'))},
              split=[object_sha256(list(ids)) for ids in parts])
    ident=meta['identity']=object_sha256(meta)
    if not smoke:
        root.mkdir(exist_ok=False);atomic(root/'manifest.json',meta);log(root,'init',identity=ident)
    gen=torch.Generator(device='cuda').manual_seed(plan['seed']);fit=method.Fit();rows={}
    for part,ids in [('fit',p.fit),('outer',p.outer)]:
        if smoke:ids=ids[:30]
        loader=OrderedImages(p.ds,p.cfg,30,0 if smoke else 3,plan['seed'])
        names=[p.ds.samples[i].file_name for i in ids]
        labels=np.asarray([p.ds.samples[i].action+p.ds.samples[i].reason for i in ids],bool)
        pos=0
        for batch in loader.order(ids):
            n=check_batch_names([batch],names,pos);sl=slice(pos,pos+n)
            np.testing.assert_array_equal(truth(batch).numpy(),labels[sl])
            raw=encode(p,batch['image'].cuda(non_blocking=True))
            field,local,aux,_,_=parent.method.old.predict(p.mod,h,raw,'paired')
            m=h['detail'];v=torch.nn.functional.layer_norm(m.kv(raw.flatten(1,2)).chunk(2,-1)[1],(128,))
            check(torch.equal(aux['ar']@v,aux['hr']),'Value identity')
            inside,outside=method.moments(m,v,aux,gen)
            views=torch.stack(local['z'].chunk(2),1).cpu().numpy()
            z=parent.axis.read(views[:,0],views[:,1],spec)
            x=method.features(inside,outside,z)
            if part=='fit':fit.add(x,z,labels[sl])
            else:
                np.testing.assert_array_equal(views,target[sl]);delta=method.apply(x,params)
                obs=dict(views=views,delta=delta.astype(np.float32),moments=inside.astype(np.float32),
                         control=outside.astype(np.float32),coarse=torch.stack(field['z'].chunk(2),1).cpu().numpy())
                for k,t in obs.items():rows.setdefault(k,[]).append(t)
            pos+=n
            if not smoke and (pos==30 or pos%1500==0 or pos==len(ids)):
                log(root,part,n=pos,peak_mib=torch.cuda.max_memory_reserved()//2**20)
        check(pos==len(ids) and digest_state(h.state_dict())==parent.WEIGHT and
              digest_state(p.backbone.state_dict())==p.public and all(t.grad is None for t in h.parameters()),'Frozen coverage')
        if part=='fit':
            check(fit.n==pos,'Fit rows');params=fit.solve()
            if not smoke:
                atomic(root/'last.pth',dict(identity=ident,n=pos,params=params))
                log(root,'frozen',n=pos,checkpoint=sha(root/'last.pth'))
    if smoke:
        print('TRAIN_OK',ident,delta.shape,flush=True);return
    result=atomic_npz(root/'pred.npz',names=np.asarray(names),y=labels,**{k:np.concatenate(v) for k,v in rows.items()})
    atomic(root/'COMPLETE.json',dict(identity=ident,n=pos,exact=True,scores={},params=params,
                                     files={'pred.npz':result},checkpoint=sha(root/'last.pth')))
    log(root,'complete',identity=ident,sha=result)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--smoke',action='store_true')
    args=p.parse_args();check(not args.root.exists(),'Unexpected destination')
    try:run(**vars(args))
    except Exception as exc:
        if args.root.is_dir():log(args.root,'failed',message=str(exc)[:350])
        raise
