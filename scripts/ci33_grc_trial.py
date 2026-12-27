"""One streamed RGB pass, no backbone feature files, one previously trained CI33 head."""
import argparse
from pathlib import Path
import numpy as np
import torch
import ci33_grc as method
import ci33_null_trial as parent
import ci33_null_exact as exact
from ci29_parent import prepare,check,read,sha
from ci30_predicate import PI
from ci33_witness import OWNER
from fate_oia.engine.ci26_base import OrderedImages,atomic,digest_state,log,object_sha256,truth
from fate_oia.engine.ci27_replay import atomic_npz
from fate_oia.engine.train_ci26 import check_batch_names


def exchange(g,coarse,states,components,bias):
    ids,diag=method.donor(coarse,g,states,method.PLAN['seed']+len(g))
    # Recipient projection, location and weights stay intact. Exchange only its 128 channel gains.
    arms=np.r_[0:4,OWNER];out=np.empty((len(g),25));same=np.empty_like(out)
    for j in range(25):
        for ix,dst in ((ids[:,arms[j]],out),(np.arange(len(g)),same)):
            dst[:,j]=np.einsum('nvd,nvd->n',components[:,:,j],states[ix])+bias[j]
    return out,same,ids,diag


@torch.no_grad()
def run(root,smoke):
    p=prepare('pilot');h,spec=exact.same_flags(p);plan=method.PLAN
    ref=Path('..')/parent.PARENT;check(sha(ref/'pred.npz')==read(ref/'COMPLETE.json')['files']['pred.npz'],'Parent')
    with np.load(ref/'pred.npz',allow_pickle=False) as f:
        np.testing.assert_array_equal(f['names'],p.names);np.testing.assert_array_equal(f['y'],p.y)
        target=np.stack([f['paired_native'],f['paired_flip']],1)
    groups=np.asarray(p.groups);parts=[p.fit,p.cal,p.outer]
    check([len(a) for a in parts]==[11646,1312,3124] and not any(set(groups[a])&set(groups[b])
          for i,a in enumerate(parts) for b in parts[:i]),'Partition')
    meta=dict(plan=plan,parent=parent.IDENTITY,weight=parent.WEIGHT,public=p.public,spec=spec,
              source={f.name:sha(f) for f in sorted(Path(__file__).parent.glob('*.py'))},
              split=[object_sha256(list(ids)) for ids in parts])
    ident=meta['identity']=object_sha256(meta)
    if not smoke:
        root.mkdir(exist_ok=False);atomic(root/'manifest.json',meta);log(root,'init',identity=ident)
    gen=torch.Generator(device='cuda').manual_seed(plan['seed']);fit=method.Fisher();output={};control={}
    for part,ids in [('fit',p.fit),('outer',p.outer),('cal',p.cal)]:
        if smoke:ids=ids[:30]
        loader=OrderedImages(p.ds,p.cfg,30,0 if smoke else 3,plan['seed'])
        names=[p.ds.samples[i].file_name for i in ids];labels=np.asarray([p.ds.samples[i].action+p.ds.samples[i].reason for i in ids],bool)
        pos=0;rows={};states=[];components=[]
        for batch in loader.order(ids):
            n=check_batch_names([batch],names,pos);sl=slice(pos,pos+n)
            np.testing.assert_array_equal(truth(batch).numpy(),labels[sl])
            raw,g=method.encode(p,batch['image'].cuda(non_blocking=True))
            field,local,aux,_,_=parent.method.old.predict(p.mod,h,raw,'paired')
            x,ortho,gain,geometry=method.design(raw,g,aux,h['detail'],gen)
            v=method.paired(local['z']).cpu().numpy();z=parent.axis.read(v[:,0],v[:,1],spec)
            if part=='fit':
                fit.add(x,torch.as_tensor(z,device='cuda'),torch.as_tensor(labels[sl],device='cuda',dtype=torch.double))
            else:
                if part=='outer':np.testing.assert_array_equal(v,target[sl])
                delta=torch.stack([(x[k]*params[k][0]).sum(-1)+params[k][1] for k in method.ARMS],1)
                check(torch.isfinite(delta).all(),'Readout')
                w,b=params['context'];u=ortho[:,0]*w*.75;f=ortho[:,1,PI.tolist()]*w*.25
                # Temporary score factors for paired negative control only. Not persisted or used for fitting.
                components.append(torch.stack((u,f),1).float().cpu().numpy());states.append(gain.float().cpu().numpy())
                obs=dict(views=v,delta=delta.float().cpu().numpy(),geometry=geometry.float().cpu().numpy(),
                         coarse=method.combine(field['z'].double().unsqueeze(-1))[:,:4,0].cpu().numpy())
                for k,a in obs.items():rows.setdefault(k,[]).append(a)
            pos+=n
            if not smoke and (pos==30 or pos%1500==0 or pos==len(ids)):
                log(root,part,n=pos,peak_mib=torch.cuda.max_memory_reserved()//2**20)
        check(pos==len(ids) and digest_state(h.state_dict())==parent.WEIGHT and
              digest_state(p.backbone.state_dict())==p.public and all(t.grad is None for t in h.parameters()),'Frozen coverage')
        if part=='fit':
            check(fit.n==pos,'Fit rows');params=fit.solve()
            if not smoke:
                atomic(root/'last.pth',dict(identity=ident,n=pos,params={k:(w.cpu(),b.cpu()) for k,(w,b) in params.items()}))
                log(root,'frozen',n=pos,checkpoint=sha(root/'last.pth'))
        elif not smoke:
            rows={k:np.concatenate(a) for k,a in rows.items()}
            swap,same,donor,diag=exchange(groups[ids],rows['coarse'],np.concatenate(states).astype(float),
                                          np.concatenate(components).astype(float),b.cpu().numpy())
            np.testing.assert_allclose(same,rows['delta'][:,0],rtol=1.e-5,atol=1.e-5)
            control[part]=diag;rows.update(names=np.array(names),y=labels,swap=swap.astype(np.float32),donor=donor,
                                           same=same.astype(np.float32))
            output.update({part+'_'+k:a for k,a in rows.items()});del components,states
    if smoke:
        print('TRAIN_OK',ident,delta.shape,geometry.mean(0).tolist(),flush=True);return
    result=atomic_npz(root/'pred.npz',**output)
    atomic(root/'COMPLETE.json',dict(identity=ident,n=3124,cal=1312,fit=fit.n,exact=True,scores={},control=control,
                                     files={'pred.npz':result},checkpoint=sha(root/'last.pth')))
    log(root,'complete',identity=ident,sha=result)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--smoke',action='store_true')
    a=ap.parse_args();check(not a.root.exists(),'Unexpected destination')
    try:run(**vars(a))
    except Exception as exc:
        if a.root.is_dir():log(a.root,'failed',message=str(exc)[:350])
        raise
