"""Read-only paired RGB replay on the 3,124-source-isolated pilot images."""
import argparse
from pathlib import Path
import numpy as np
import torch
import ci33_boundary as method
import ci33_null_trial as parent
from ci29_parent import check,prepare,read,sha,SEED
from ci33_trial import encode
from ci33_axis import read as decode
import ci30_audit as audit
import ci30_predicate as dec


@torch.no_grad()
def run(root,smoke):
    from fate_oia.engine.ci26_base import OrderedImages,truth,log,digest_state,atomic,object_sha256
    from fate_oia.engine.ci27_replay import atomic_npz
    from fate_oia.engine.train_ci26 import check_batch_names,verify_space
    p=prepare('pilot');h,spec=parent.restore(p);h.requires_grad_(True)
    ids=p.outer[:30] if smoke else p.outer;names=p.names[:len(ids)]
    ref=Path('..')/parent.PARENT;prev=read(ref/'COMPLETE.json')
    check(sha(ref/'pred.npz')==prev['files']['pred.npz'],'Reference data')
    with np.load(ref/'pred.npz',allow_pickle=False) as d:
        check(d['names'].tolist()==p.names and np.array_equal(d['y'],p.y),'Row drift')
        base=np.stack([d['paired_native'],d['paired_flip']],axis=1)
    m=dict(parent=parent.IDENTITY,weights=parent.WEIGHT,public=p.public,plan=method.PLAN,spec=spec,
           arms=list(method.ARMS),split=read(ref/'manifest.json')['split'],seed=SEED,
           source={a.name:sha(a) for a in sorted(Path(__file__).parent.glob('*.py'))})
    m['identity']=object_sha256(m);pos=0;rows={}
    if not smoke:
        atomic(root/'manifest.json',m);log(root,'init',identity=m['identity'],free_mib=verify_space(root,p.opt))
    loader=OrderedImages(p.ds,p.cfg,30,1 if smoke else 3,SEED+1)
    for b in loader.order(ids):
        n=check_batch_names([b],names,pos);ix=slice(pos,pos+n)
        check(np.array_equal(truth(b).numpy(),p.y[ix]),'Targets')
        batch=method.interventions(p.mod,h,encode(p,b['image'].cuda(non_blocking=True)),pos)
        for k,v in batch.items():rows.setdefault(k,[]).append(v.cpu().numpy())
        np.testing.assert_array_equal(rows['views'][-1],base[ix]);pos+=n
        if not smoke and (pos==n or pos%900==0 or pos==len(ids)):log(root,'eval',n=pos)
    check(pos==len(ids) and digest_state(h.state_dict())==parent.WEIGHT and
          digest_state(p.backbone.state_dict())==p.public and all(v.grad is None for v in h.parameters()),'Weights')
    out={k:np.concatenate(v) for k,v in rows.items()};y=p.y[:pos].astype(bool);scores={}
    for k in ['original',*method.ARMS]:
        v=out['views'].copy()
        if k!='original':v[:,:,:4]=out[k]
        z=decode(v[:,0],v[:,1],spec);prob=dec.sigmoid(z);bits=prob>=p.tau
        if k=='original':reference=bits
        r=audit.evaluate(y,bits,prob,reference);scores[k]={j:r[j] for j in ('f1','equal_tp','corrected','harmed')}
    if smoke:
        print('BOUNDARY_OK',m['identity'],pos,torch.cuda.max_memory_reserved()//2**20,flush=True);return
    digest=atomic_npz(root/'pred.npz',names=np.array(names),y=y,tau=p.tau,**out)
    atomic(root/'COMPLETE.json',dict(identity=m['identity'],n=pos,exact=True,weights=parent.WEIGHT,
           checkpoint=prev['checkpoint'],scores=scores,files={'pred.npz':digest}))
    log(root,'complete',scores=scores,digest=digest)


if __name__=='__main__':
    from fate_oia.engine.ci26_base import log
    ap=argparse.ArgumentParser();ap.add_argument('--root',required=True,type=Path);ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args()
    if args.smoke:run(**vars(args))
    else:
        args.root.mkdir(exist_ok=False)
        try:run(**vars(args))
        except Exception as exc:log(args.root,'failed',message=str(exc)[:420]);raise
