"""Retry only the held-out pass of a frozen probe after a failed replay guard."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import ci33_null_trial as trial
from ci29_parent import check, read, sha, SEED
from fate_oia.engine.ci26_base import OrderedImages, atomic, digest_state, log, object_sha256, truth
from fate_oia.engine.ci27_replay import atomic_npz
from fate_oia.engine.train_ci26 import check_batch_names, verify_space

SOURCE='06cfea775d5d50b22c8db487b6070d1f2704032b37aee74d40fd0a679ed383f0'
FROZEN='9b79fef6b7db7c877cd58773a79db0deb0e9c7fa415c19c4a33de519e65bc19b'


def inputs(root):
    src=root.parent/'ci29_ci33null01';m=read(src/'manifest.json')
    journal=[json.loads(s) for s in (src/'events.jsonl').read_bytes().splitlines() if b'stdout_lost' not in s]
    check(m['identity']==SOURCE==object_sha256({k:v for k,v in m.items() if k!='identity'}) and
          m['weights']==trial.WEIGHT and m['parent']==trial.IDENTITY and not (src/'COMPLETE.json').exists() and
          journal[-1]['event']=='failed' and journal[-1]['message']=='RGB replay','Unexpected failed attempt')
    check(all(sha(Path(__file__).parent/k)==v for k,v in m['source'].items()),'Probe code drift')
    freeze,=[s for s in journal if s['event']=='frozen']
    check(freeze['n']==freeze['valid_donors']==11646 and sha(src/'probe.pth')==freeze['params']==FROZEN,'Probe drift')
    ck=torch.load(src/'probe.pth',map_location='cpu',weights_only=True)
    check(ck['identity']==SOURCE and set(ck['params'])==set(trial.method.ARMS),'Probe identity')
    params={k:[t.cuda() for t in pair] for k,pair in ck['params'].items()}
    p=trial.parent.prepare('pilot');h,spec=trial.restore(p)
    check(spec==m['spec'] and p.public==m['public'] and
          [object_sha256(x) for x in (p.fit,p.cal,p.outer)]==m['split'],'Changed reference protocol')
    prev=root.parent/trial.PARENT;path=prev/'pred.npz'
    check(sha(path)==read(prev/'COMPLETE.json')['files']['pred.npz'],'Parent rows')
    with np.load(path,allow_pickle=False) as d:
        np.testing.assert_array_equal(d['names'],p.names);np.testing.assert_array_equal(d['y'],p.y)
        np.testing.assert_array_equal(d['tau'],p.tau);ref=np.stack([d['paired_native'],d['paired_flip']],1)
    m['source'][Path(__file__).name]=sha(Path(__file__))
    m.update(recovered_from=SOURCE,frozen_sha=FROZEN,fit_log=sha(src/'events.jsonl'))
    del m['identity'];m['identity']=object_sha256(m)
    return p,h,m,ref,params,src


@torch.no_grad()
def run(root,smoke):
    p,h,m,ref,params,src=inputs(root);qr=trial.method.basis(h)
    if not smoke:
        import os
        atomic(root/'manifest.json',m);os.link(src/'probe.pth',root/'probe.pth')
        log(root,'init',identity=m['identity'],free_mib=verify_space(root,p.opt))
        log(root,'reuse_frozen',n=11646,params=FROZEN,valid_donors=11646,source=SOURCE,fit_log=m['fit_log'])
    gid=np.unique(p.groups,return_inverse=True)[1].reshape(-1)
    loader=OrderedImages(p.eval_ds,p.cfg,30,3,SEED+1);record={};pos=0;different=[]
    ids=p.outer[:30] if smoke else p.outer
    for b in loader.order(ids):
        n=check_batch_names([b],p.names,pos);g=torch.as_tensor(gid[ids[pos:pos+n]],device='cuda')
        np.testing.assert_array_equal(truth(b).numpy(),p.y[pos:pos+n])
        raw=trial.encode(p,b['image'].cuda(non_blocking=True))
        _,local,aux,_,both=trial.method.old.predict(p.mod,h,raw,'paired')
        views=torch.stack(local['z'].chunk(2),1);before=views.cpu().numpy().copy()
        feat,stats=trial.method.measurements(raw,local,aux,qr,g,SEED+pos)
        delta=trial.method.apply(feat,params);v=views.cpu().numpy();diff=np.abs(v-ref[pos:pos+n])
        check(np.array_equal(before,v) and np.isfinite(diff).all(),'View mutation')
        if np.any(diff):
            different.append(dict(start=pos,count=(diff!=0).sum((0,2)).tolist(),peak=diff.max((0,2)).tolist(),
                                  rows=int((diff!=0).any((1,2)).sum()),first=np.argwhere(diff!=0)[0].tolist()))
        check(stats['valid'].all() and (g[stats['donor']]!=g[:,None]).all(),'Outer donor')
        stats['donor']+=pos
        for k,t in dict(delta,**stats,views=views).items():record.setdefault(k,[]).append(t.cpu().numpy())
        pos+=n;del raw,feat,aux,local,both
        if not smoke and (pos==n or pos%1500==0 or pos==len(ids)):
            log(root,'outer',n=pos,differing_batches=len(different),peak_mib=torch.cuda.max_memory_reserved()//2**20)
    if smoke:
        print('NULL_OK',m['identity'],different,flush=True);return
    check(pos==3124 and digest_state(h.state_dict())==trial.WEIGHT and digest_state(p.backbone.state_dict())==p.public,
          'Frozen model drift')
    out={k:np.concatenate(v) for k,v in record.items()};v=out['views'];y=p.y.astype(bool)
    spec=m['spec'];z=trial.axis.read(v[:,0],v[:,1],spec);original=trial.axis.read(ref[:,0],ref[:,1],spec)
    bits=lambda q:trial.dec.sigmoid(q)>=p.tau
    diff=dict(batches=different,changed_bits=int((bits(z)!=bits(original)).sum()),
              rows=int((v!=ref).any((1,2)).sum()),max_logit=float(abs(z-original).max()),
              names_equal=True,labels_equal=True,source=SOURCE)
    atomic(root/'alignment.json',diff)
    if different:
        atomic_npz(root/'diagnostic_only.npz',names=np.asarray(p.names),tau=p.tau,y=y,**out)
        raise ValueError('Not exact: '+str({k:v for k,v in diff.items() if k!='batches'})+' '+str(different[:1]))
    scores={}
    for k in ['baseline',*trial.method.ARMS]:
        q=z.copy()
        if k!='baseline':q[:,:4]+=out[k]
        check(np.isfinite(q).all(),'Invalid outputs')
        s=trial.audit.evaluate(y,bits(q),trial.dec.sigmoid(q),bits(z))
        scores[k]={j:s[j] for j in ['f1','corrected','harmed','equal_tp']}
    digest=atomic_npz(root/'pred.npz',names=np.asarray(p.names),tau=p.tau,y=y,**out)
    atomic(root/'COMPLETE.json',dict(identity=m['identity'],scores=scores,exact=True,n=len(y),fit=len(p.fit),
           files={'pred.npz':digest},checkpoint=sha(root/'probe.pth'),weights=trial.WEIGHT,alignment=sha(root/'alignment.json')))
    log(root,'complete',scores=scores,digest=digest)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',required=True,type=Path);ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args()
    if args.smoke:run(**vars(args))
    else:
        args.root.mkdir(exist_ok=False)
        try:run(**vars(args))
        except Exception as exc:
            log(args.root,'failed',message=str(exc)[:450]);raise
