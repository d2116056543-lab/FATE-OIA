"""One original/flip RGB pass, discharge calibration before opening the held-out partition."""
import argparse
from pathlib import Path
import numpy as np
import torch
import ci33_vspace as method
import ci33_null_trial as parent
import ci33_null_exact as exact
from ci29_parent import prepare, check, read, sha
from ci33_trial import encode
from fate_oia.engine.ci26_base import OrderedImages, atomic, digest_state, log, object_sha256, truth
from fate_oia.engine.ci27_replay import atomic_npz
from fate_oia.engine.train_ci26 import check_batch_names


@torch.no_grad()
def run(root, smoke):
    p = prepare('pilot'); h, spec = exact.same_flags(p); plan = method.PLAN
    base = Path('..')/parent.PARENT
    check(sha(base/'pred.npz')==read(base/'COMPLETE.json')['files']['pred.npz'], 'Old logits changed')
    with np.load(base/'pred.npz',allow_pickle=False) as old:
        np.testing.assert_array_equal(old['names'],p.names); np.testing.assert_array_equal(old['y'],p.y)
        target = np.stack([old['paired_native'], old['paired_flip']],1)
    q, errors = method.basis(h['detail'].kv.weight)
    parts = [('fit',p.fit),('cal',p.cal),('outer',p.outer)]
    groups=np.asarray(p.groups)
    for i,(key,ids) in enumerate(parts):
        check(len(ids)==plan[key] and not any(set(groups[ids])&set(groups[b]) for _,b in parts[:i]), 'Split')
    m = dict(plan=plan, parent=parent.IDENTITY, weight=parent.WEIGHT, public=p.public, spec=spec,
             basis=errors, source={f.name:sha(f) for f in sorted(Path(__file__).parent.glob('*.py'))},
             split=[object_sha256(list(ids)) for _,ids in parts])
    ident=m['identity']=object_sha256(m)
    if not smoke:
        root.mkdir(exist_ok=False); atomic(root/'manifest.json',m); log(root,'init',identity=ident)
    fits = [method.PartialFit(),method.PartialFit()]; rows={}; selected=None
    for part, ids in parts:
        if smoke: ids=ids[:30]
        loader=OrderedImages(p.ds,p.cfg,30,0 if smoke else 3,plan['seed'])
        names=[p.ds.samples[i].file_name for i in ids]
        labels=np.asarray([p.ds.samples[i].action+p.ds.samples[i].reason for i in ids],bool)
        pos=0; pred=[]; view=[]; anchor=[]
        for batch in loader.order(ids):
            n=check_batch_names([batch],names,pos); sl=slice(pos,pos+n)
            np.testing.assert_array_equal(truth(batch).numpy(),labels[sl])
            raw=encode(p,batch['image'].cuda(non_blocking=True))
            _,local,aux,_,_=parent.method.old.predict(p.mod,h,raw,'paired')
            x=method.extract(raw,local,aux,q); del raw, aux
            v=torch.stack(local['z'].chunk(2),1).cpu().numpy()
            if part=='outer': np.testing.assert_array_equal(v,target[sl])
            old_z=parent.axis.read(v[:,0],v[:,1],spec)
            unprojected=parent.dec.signed_readout(v[:,0],v[:,1],spec['edges'],spec['prior'],mode='mirror_only')
            offset=np.c_[old_z[:,2:4],unprojected[:,13:19]]
            z=torch.from_numpy(old_z).cuda(); pos+=n
            if part=='fit':
                t=np.c_[labels[sl,2:4],labels[sl,13:19]]
                for fit, f, j in zip(fits,x,[slice(2),slice(2,8)]):
                    fit.add(f,z,torch.from_numpy(offset[:,j]).cuda(),torch.from_numpy(t[:,j]).cuda())
            else:
                delta=torch.cat([method.apply(f,z,w) for f,w in zip(x,params)],-1)
                check(torch.isfinite(delta).all(), 'Nonfinite outputs')
                pred.append((delta if part=='cal' else delta[:,:,selected]).cpu().numpy())
                view.append(v); anchor.append(offset)
            if not smoke and (pos==30 or pos%1500==0 or pos==len(ids)):
                log(root,part,n=pos,peak_mib=torch.cuda.max_memory_reserved()//2**20)
        check(len(ids)==pos and digest_state(h.state_dict())==parent.WEIGHT and
              digest_state(p.backbone.state_dict())==p.public, 'Missing examples or drift')
        if part=='fit':
            params=[fit.solve() for fit in fits]; del fits
            if not smoke:
                atomic(root/'last.pth',dict(identity=ident,n=pos,weights=[{k:v.cpu() for k,v in w.items()} for w in params]))
                log(root,'frozen',n=pos,checkpoint=sha(root/'last.pth'))
            continue
        rows.update({part+'_'+k:v for k,v in dict(names=np.asarray(names), y=labels, views=np.concatenate(view),
                                                 offset=np.concatenate(anchor), delta=np.concatenate(pred)).items()})
        if part=='cal':
            a=list(method.ARMS).index(plan['primary'])
            o=rows['cal_offset'][:,None]+rows['cal_delta'][:,a]
            y=np.c_[labels[:,2:4],labels[:,13:19]][:,None]
            err=np.logaddexp(0.,o)-y*o
            bce=.5*(err[:,:,:2].mean((0,2))+err[:,:,2:].mean((0,2)))
            selected=int(bce.argmin())
            if not smoke: log(root,'scale',index=selected,bce=bce.tolist())
    if smoke:
        print('TRAIN_OK',ident,errors,rows['outer_delta'].shape,flush=True); return
    result=atomic_npz(root/'pred.npz',**rows)
    atomic(root/'COMPLETE.json',dict(identity=ident,n=pos,exact=True,scores={},selected=selected,
                                    files={'pred.npz':result},checkpoint=sha(root/'last.pth')))
    log(root,'complete',identity=ident,sha=result)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args()
    if args.smoke: run(**vars(args))
    else:
        check(not args.root.exists(), 'Occupied destination')
        try: run(**vars(args))
        except Exception as exc:
            if args.root.is_dir(): log(args.root,'failed',message=str(exc)[:350])
            raise
