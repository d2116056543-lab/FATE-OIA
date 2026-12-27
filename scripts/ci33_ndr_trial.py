"""Matched high-density window probes. Fit parameters exclusively on original training-side images."""
import argparse
from pathlib import Path
import numpy as np
import torch
import ci33_ndr as method
from ci33_grc import Fisher
from ci33_fovea import DualResolution,unpack
import ci33_null_trial as parent
import ci33_null_exact as exact
from ci29_parent import prepare,check,read,sha
from ci33_trial import encode
from fate_oia.engine.ci26_base import OrderedImages,atomic,digest_state,log,object_sha256,truth
from fate_oia.engine.ci27_replay import atomic_npz
from fate_oia.engine.train_ci26 import check_batch_names


@torch.no_grad()
def run(root,smoke):
    p=prepare('pilot');h,spec=exact.same_flags(p);plan=method.PLAN
    parent_path=Path('..')/parent.PARENT;ref=root.parent/'ci29_ci33steer01'
    check(sha(parent_path/'pred.npz')==read(parent_path/'COMPLETE.json')['files']['pred.npz'],'Parent')
    link=sha(ref/'pred.npz');check(link=='417f74bb84c7f725834b2d71da9383725e38b2a7a18d8a8c21e48881ccdf3e34','Reference')
    groups=np.asarray(p.groups);parts=[p.fit,p.cal,p.outer];p.ds.transform=DualResolution()
    check([len(x) for x in parts]==[11646,1312,3124] and not any(set(groups[x])&set(groups[y])
          for i,x in enumerate(parts) for y in parts[:i]),'Partition')
    meta=dict(plan=plan,parent=parent.IDENTITY,weight=parent.WEIGHT,public=p.public,spec=spec,reference=link,
              source={f.name:sha(f) for f in sorted(Path(__file__).parent.glob('*.py'))},
              split=[object_sha256(list(ids)) for ids in parts]);ident=meta['identity']=object_sha256(meta)
    if not smoke:
        root.mkdir(exist_ok=False);atomic(root/'manifest.json',meta);log(root,'init',identity=ident)
    fit=Fisher();diag=method.Diagonal();output={};loader=OrderedImages(p.ds,p.cfg,30,0 if smoke else 3,plan['seed'])
    for part,ids in [('fit',p.fit),('outer',p.outer),('cal',p.cal)]:
        if smoke:ids=ids[:30]
        names=[p.ds.samples[i].file_name for i in ids];labels=np.asarray([p.ds.samples[i].action+p.ds.samples[i].reason for i in ids],bool)
        if part!='fit':
            # Only for exact replay checks and the unchanged signed-mass comparator. Never used for crop selection.
            with np.load(ref/'pred.npz',allow_pickle=False) as a:
                np.testing.assert_array_equal(a[part+'_names'][:len(ids)],names);target=a[part+'_views'][:len(ids)]
                output[part+'_delta']=a[part+'_delta'][:len(ids)]
        pos=0;rows={}
        for batch in loader.order(ids):
            n=check_batch_names([batch],names,pos);sl=slice(pos,pos+n)
            np.testing.assert_array_equal(truth(batch).numpy(),labels[sl]);low,high=unpack(batch['image'])
            low=low.cuda(non_blocking=True);high=high.cuda(non_blocking=True)
            raw=encode(p,low);field,local,aux,_,_=parent.method.old.predict(p.mod,h,raw,'paired')
            x,pooled,box,geo=method.design(p.backbone,h,aux,field['z'],local['z'],low,high)
            v=torch.stack(local['z'].chunk(2),1).cpu().numpy()
            if part=='fit':
                z=parent.axis.read(v[:,0],v[:,1],spec)
                prior=torch.as_tensor(z,device='cuda');y=torch.as_tensor(labels[sl],device='cuda',dtype=torch.double)
                fit.add(x,prior,y);diag.add(pooled,prior,y)
            else:
                np.testing.assert_array_equal(v,target[sl]);values={k:(t*params[k][0]).sum(-1)+params[k][1] for k,t in x.items()}
                values['bypass']=pooled@w.T+bias;da=torch.stack([values[k] for k in method.ARMS],1)
                check(torch.isfinite(da).all(),'Scalar readout')
                for k,t in dict(views=v,box=box.cpu().numpy(),geometry=geo.cpu().numpy(),
                                update=da.cpu().numpy()).items():rows.setdefault(k,[]).append(t)
            pos+=n
            if not smoke and (pos==30 or pos%1500==0 or pos==len(ids)):
                log(root,part,n=pos,peak_mib=torch.cuda.max_memory_reserved()//2**20)
        check(pos==len(ids) and digest_state(h.state_dict())==parent.WEIGHT and
              digest_state(p.backbone.state_dict())==p.public and all(t.grad is None for t in h.parameters()),'Model drift')
        if part=='fit':
            check(fit.n==diag.n==pos,'Fit count');params=fit.solve();w,bias=diag.solve()
            if not smoke:
                snapshot={k:(u.cpu(),v.cpu()) for k,(u,v) in params.items()}
                atomic(root/'last.pth',dict(identity=ident,n=pos,probes=snapshot,w=w.cpu(),bias=bias.cpu()))
                log(root,'frozen',n=pos,checkpoint=sha(root/'last.pth'))
        else:
            output.update({part+'_'+k:np.concatenate(a) for k,a in rows.items()})
            output[part+'_names']=np.asarray(names);output[part+'_y']=labels
    if smoke:print('TRAIN_OK',ident,da.shape,flush=True);return
    result=atomic_npz(root/'pred.npz',**output)
    atomic(root/'COMPLETE.json',dict(identity=ident,n=3124,cal=1312,fit=fit.n,exact=True,scores={},
                                     files={'pred.npz':result},checkpoint=sha(root/'last.pth')))
    log(root,'complete',identity=ident,sha=result)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--smoke',action='store_true')
    a=ap.parse_args();check(not a.root.exists(),'Unexpected destination')
    try:run(**vars(a))
    except Exception as exc:
        if a.root.is_dir():log(a.root,'failed',message=str(exc)[:350])
        raise
