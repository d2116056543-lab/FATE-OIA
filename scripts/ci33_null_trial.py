"""Frozen paired head. Stream sufficient statistics on fit; do not persist backbone tensors."""
import argparse
from pathlib import Path
import numpy as np
import torch
import ci29_parent as parent
from ci29_parent import check, read, sha, SEED
import ci30_audit as audit
import ci30_predicate as dec
import ci33_axis as axis
import ci33_null as method
from ci33_trial import encode
from ci33_moments import grammar

PARENT = 'ci29_ci33fine01'
IDENTITY = '7ee7d05f53aeed77cbd99b1bd7ffa22a13bd6014d86368e05a2d62aa54b249b4'
WEIGHT = '0a748ed2db922ad9297da052df107c3c5a873419a5cec670417d3435ecf380b3'


def restore(p):
    from fate_oia.engine.ci26_base import digest_state
    root=Path('..')/PARENT; m=read(root/'manifest.json'); e=read(root/'COMPLETE.json')
    check(m['identity']==IDENTITY==e['identity'] and m['frozen']==p.public and e['exact'] and
          e['trained']['paired']==WEIGHT and m['tau']==p.tau.tolist(),'Wrong reference model')
    path=root/'last.pth';check(sha(path)==e['checkpoint'],'Reference checkpoint changed')
    ck=torch.load(path,map_location='cpu',weights_only=True)
    check(ck['identity']==IDENTITY and ck['step']==1556,'Reference time')
    h=method.old.fresh(p)['paired']
    state={k[len('paired.'):]:v for k,v in ck['nets'].items() if k.startswith('paired.')}
    h.load_state_dict(state,strict=True);h.eval().requires_grad_(False)
    check(digest_state(h.state_dict())==WEIGHT,'Wrong parameter state')
    f=h['field'];w=(f.signs*torch.nn.functional.softplus(f.factor)).cpu().numpy()
    y=np.array([p.ds.samples[i].action+p.ds.samples[i].reason for i in p.fit],bool)
    spec=dict(mirror=.25,reflect=dec.PI.tolist(),tau=m['tau'],prior=f.prior.tolist(),edges=w.tolist(),groups=grammar(y)[:2])
    return h,spec


@torch.no_grad()
def run(root,smoke):
    from fate_oia.engine.ci26_base import OrderedImages, truth, digest_state, object_sha256, atomic, log
    from fate_oia.engine.ci27_replay import atomic_npz
    from fate_oia.engine.train_ci26 import check_batch_names, verify_space
    p=parent.prepare('pilot');h,spec=restore(p);qr=method.basis(h)
    gid=np.unique(p.groups,return_inverse=True)[1].reshape(-1)
    check(not set(gid[p.fit])&set(gid[p.outer]),'Overlapping prefixes')
    m=dict(plan=method.PLAN,arms=list(method.ARMS),parent=IDENTITY,weights=WEIGHT,public=p.public,
           source={f.name:sha(f) for f in sorted(Path(__file__).parent.glob('*.py'))},
           split=[object_sha256(x) for x in (p.fit,p.cal,p.outer)],spec=spec,seed=SEED)
    m['identity']=object_sha256(m)
    if not smoke:
        atomic(root/'manifest.json',m); log(root,'init',identity=m['identity'],free_mib=verify_space(root,p.opt))
    loader=OrderedImages(p.ds,p.cfg,30,1 if smoke else 4,SEED)
    fit=method.StreamingFit();record={};nvalid=0
    for phase,ids in [('fit',p.fit),('outer',p.outer)]:
        if smoke:ids=ids[:30]
        names=[p.ds.samples[j].file_name for j in ids];pos=0
        for b in loader.order(ids):
            n=check_batch_names([b],names,pos)
            g=torch.as_tensor(gid[ids[pos:pos+n]],device='cuda')
            raw=encode(p,b['image'].cuda(non_blocking=True))
            _,local,aux,_,both=method.old.predict(p.mod,h,raw,'paired')
            feat,stats=method.measurements(raw,local,aux,qr,g,SEED+pos)
            if phase=='fit':
                fit.add(feat,both[:n,:4],truth(b)[:,:4].cuda())
                nvalid+=int(stats['valid'].sum())
            else:
                delta=method.apply(feat,params)
                check(np.array_equal(truth(b).numpy(),p.y[pos:pos+n]),'Label alignment')
                check(stats['valid'].all() and (g[stats['donor']]!=g[:,None]).all(),'Outer donor')
                stats['donor']+=pos
                for k,t in dict(delta,**stats,views=torch.stack(local['z'].chunk(2),1)).items():
                    record.setdefault(k,[]).append(t.cpu().numpy())
            del raw,feat,aux,local,both
            pos+=n
            if not smoke and (pos==n or pos%1500==0 or pos==len(ids)):
                log(root,phase,n=pos,peak_mib=torch.cuda.max_memory_reserved()//2**20)
        check(pos==len(ids),'Incomplete input')
        if phase=='fit':
            check(fit.n==len(ids),'Fit count');params=fit.solve();del fit
            if not smoke:
                # Save only the linear probes, never individual image representations.
                atomic(root/'probe.pth',dict(identity=m['identity'],params={k:[a.cpu() for a in v] for k,v in params.items()}))
                log(root,'frozen',n=pos,valid_donors=nvalid,params=sha(root/'probe.pth'))
    check(digest_state(h.state_dict())==WEIGHT and digest_state(p.backbone.state_dict())==p.public,'Frozen state drift')
    out={k:np.concatenate(v) for k,v in record.items()};v=out['views']
    z=axis.read(v[:,0],v[:,1],spec);y=p.y[:len(z)].astype(bool)
    base=dec.sigmoid(z)>=p.tau;scores={}
    for k in ['baseline',*method.ARMS]:
        q=z.copy()
        if k!='baseline':q[:,:4]+=out[k]
        check(np.isfinite(q).all(),'Nonfinite output')
        pr=dec.sigmoid(q);s=audit.evaluate(y,pr>=p.tau,pr,base)
        scores[k]=dict((j,s[j]) for j in ['f1','corrected','harmed','equal_tp'])
    if smoke:
        print('NULL_OK',m['identity'],torch.cuda.max_memory_reserved()//2**20,flush=True);return
    prev=Path('..')/PARENT
    check(sha(prev/'pred.npz')==read(prev/'COMPLETE.json')['files']['pred.npz'],'Changed reference rows')
    with np.load(prev/'pred.npz',allow_pickle=False) as prior:
        check(np.array_equal(prior['names'],p.names) and np.array_equal(prior['y'],y) and
              np.array_equal(prior['paired_native'],v[:,0]) and np.array_equal(prior['paired_flip'],v[:,1]),'RGB replay')
    check(len(y)==3124,'Wrong evaluation size')
    digest=atomic_npz(root/'pred.npz',names=np.asarray(p.names),tau=p.tau,y=y,**out)
    atomic(root/'COMPLETE.json',dict(identity=m['identity'],scores=scores,exact=True,n=len(y),fit=len(p.fit),
           files={'pred.npz':digest},checkpoint=sha(root/'probe.pth'),weights=WEIGHT))
    log(root,'complete',scores=scores,digest=digest)


if __name__=='__main__':
    from fate_oia.engine.ci26_base import log
    a=argparse.ArgumentParser();a.add_argument('--root',type=Path,required=True);a.add_argument('--smoke',action='store_true')
    args=a.parse_args()
    if args.smoke:run(**vars(args))
    else:
        args.root.mkdir(exist_ok=False)
        try:run(**vars(args))
        except Exception as exc:
            log(args.root,'failed',message=str(exc)[:450]);raise
