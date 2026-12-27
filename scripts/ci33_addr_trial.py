"""Frozen four-epoch parent, one fresh fit-side layer-7 projection per arm, one RGB stream."""
import argparse
import math
from pathlib import Path
import numpy as np
import torch
import ci33_addr as method
import ci33_null_trial as previous
from ci29_parent import prepare, check, sha, read
from ci33_trial import encode
from ci33_axis import read as decode
from ci30_audit import evaluate
from ci30_predicate import sigmoid
from fate_oia.engine.ci26_base import OrderedImages, atomic, log, digest_state, object_sha256, truth
from fate_oia.engine.ci27_replay import atomic_npz
from fate_oia.engine.train_ci26 import shuffled,check_batch_names


@torch.no_grad()
def middle(b,im):
    with torch.autocast('cuda',dtype=torch.bfloat16):
        h=b.prepare(im)
        for block in b.blocks[:7]:h=block(h)
        return b.norm(h)[:,5:].float()


def run(root,smoke,resume):
    p=prepare('pilot');frozen,spec=previous.restore(p)
    plan=method.PLAN;seed=plan['seed'];torch.manual_seed(seed);probe=method.Heads().cuda()
    fit=p.fit;groups=np.asarray(p.groups)[fit];labels=np.asarray([p.ds.samples[j].action+p.ds.samples[j].reason for j in fit],dtype=np.int64)
    donor=method.donors(labels,groups,325132);parts,stats=method.decompose(labels);order=shuffled(list(range(len(fit))),seed)
    fit_ids=[fit[i] for i in order];names=[p.ds.samples[i].file_name for i in fit_ids]
    rate=(labels[:,19:].sum(0)+1)/(len(labels)+2);rate=(rate+rate[method.SWAP])/2
    balance=torch.tensor(np.clip(np.sqrt((1-rate)/rate),1,8),dtype=torch.float32,device='cuda')
    gid=np.unique(groups,return_inverse=True)[1].reshape(-1);parent=Path('..')/previous.PARENT
    check(len(fit)==11646 and len(p.outer)==3124 and not set(groups)&set(np.asarray(p.groups)[p.outer]),'Split')
    check(sha(parent/'pred.npz')==read(parent/'COMPLETE.json')['files']['pred.npz'],'Parent prediction file')
    with np.load(parent/'pred.npz',allow_pickle=False) as f:
        np.testing.assert_array_equal(f['names'],p.names);np.testing.assert_array_equal(f['y'],p.y)
        baseline=np.stack((f['paired_native'],f['paired_flip']),1)
    m=dict(plan=plan,parent=previous.IDENTITY,weight=previous.WEIGHT,public=p.public,spec=spec,init=digest_state(probe.state_dict()),
           order=object_sha256(fit_ids),names=object_sha256(p.names),donors=object_sha256(donor.tolist()),decomposition=stats,
           splits=[object_sha256(list(ids)) for ids in (fit,p.cal,p.outer)],
           source={f.name:sha(f) for f in sorted(Path(__file__).parent.glob('*.py'))})
    ident=m['identity']=object_sha256(m);opt=torch.optim.AdamW(probe.parameters(),lr=.003,weight_decay=.01)
    path=root/'addr.pth';pos=0;totals=np.zeros(6,dtype=np.int64);step=0
    if not smoke:
        if resume:
            check(m==read(root/'manifest.json'),'Resume mismatch')
            if path.exists():
                ck=torch.load(path,map_location='cpu',weights_only=True);check(ck['identity']==ident,'Incomplete snapshot')
                pos=ck['pos'];step=ck['step'];totals=np.asarray(ck['pairs']);probe.load_state_dict(ck['head']);opt.load_state_dict(ck['opt'])
        else:atomic(root/'manifest.json',m)
        log(root,'init',identity=ident,resume=pos)
    loader=OrderedImages(p.ds,p.cfg,30,0 if smoke else 3,seed)
    for batch in loader.order(fit_ids[pos:]):
        n=check_batch_names([batch],names,pos);idx=order[pos:pos+n];step+=1;rgb=batch['image'].cuda(non_blocking=True)
        y=truth(batch).cuda().float();np.testing.assert_array_equal(y.cpu().numpy(),labels[idx])
        def gpu(v):return torch.as_tensor(v,dtype=torch.float32,device='cuda')
        x=middle(p.backbone,torch.cat([rgb,rgb.flip(-1)]));opt.zero_grad(set_to_none=True)
        losses,counts=method.train_loss(probe,x,y,gpu(labels[donor[idx]]),gpu(parts[idx]),torch.as_tensor(gid[idx],device='cuda'),balance,step)
        losses.sum().backward();del x
        check(torch.isfinite(losses).all(),'Loss');totals+=counts.cpu().numpy()
        for v in probe.parameters():
            grad=v.grad.reshape(len(method.HEADS),-1);check(torch.isfinite(grad).all(),'Bad gradient')
            grad.div_(grad.norm(dim=1,keepdim=True).clamp_min(1.))
        opt.param_groups[0]['lr']=.003*min(1.,step/12)*(.55+.45*math.cos(math.pi*max(0,step-12)/377))
        opt.step();pos+=n
        if smoke:break
        if step==1 or step%25==0 or pos==len(fit):
            atomic(path,dict(identity=ident,pos=pos,step=step,pairs=totals.tolist(),head=probe.state_dict(),opt=opt.state_dict()))
            log(root,'fit',step=step,n=pos,pairs=totals.tolist(),loss=losses.tolist(),peak_mib=torch.cuda.max_memory_reserved()//2**20)
    if not smoke:check(pos==11646 and step==389 and (totals>0).all(),'Training coverage')
    probe.eval();h=digest_state(probe.state_dict());rows={};pos=0
    with torch.no_grad():
        # Match the pilot CUDA path (ci33_null_exact). The optimizer owns only the probe.
        frozen.requires_grad_(True)
        check(not frozen.training and not set(frozen.parameters())&set(probe.parameters()),'Parent shared')
        for batch in loader.order(p.outer[:30] if smoke else p.outer):
            n=check_batch_names([batch],p.names,pos);index=p.outer[pos:pos+n];np.testing.assert_array_equal(truth(batch).numpy(),p.y[pos:pos+n])
            raw=encode(p,batch['image'].cuda(non_blocking=True));out=method.intervene(p,frozen,probe,raw,index,previous.method.old)
            np.testing.assert_array_equal(out['views'],baseline[pos:pos+n]);pos+=n
            if smoke:
                print('ADDRESS_OK',n,losses.tolist(),totals.tolist(),list(out),flush=True);return
            for key,v in out.items():rows.setdefault(key,[]).append(v)
            if pos==30 or pos%600==0 or pos==3124:log(root,'rgb',n=pos,peak_mib=torch.cuda.max_memory_reserved()//2**20)
    check(pos==3124 and digest_state(frozen.state_dict())==previous.WEIGHT and digest_state(probe.state_dict())==h and
          digest_state(p.backbone.state_dict())==p.public and all(t.grad is None for t in frozen.parameters()),'Frozen path')
    rows={k:np.concatenate(v) for k,v in rows.items()};base=decode(baseline[:,0],baseline[:,1],spec);before=sigmoid(base)>=p.tau
    stats={};y=p.y.astype(bool)
    for k in ['original',plan['primary'],*plan['controls']]:
        z=base.copy()
        if k!='original':
            # Protect the original reason readout, including its already-decoded action-to-reason messages.
            diff=rows[k][...,0].astype(float)-baseline[:,:,2:4].astype(float)
            z[:,2:4]+=.75*diff[:,0]+.25*diff[:,1,::-1]
        r=evaluate(y,sigmoid(z)>=p.tau,sigmoid(z),before)
        stats[k]={j:r[j] for j in ('f1','equal_tp','corrected','harmed')}
    result=atomic_npz(root/'pred.npz',names=np.asarray(p.names),y=y,tau=p.tau,**rows)
    atomic(root/'COMPLETE.json',dict(identity=ident,steps=step,n=pos,scores=stats,exact=True,pairs=totals.tolist(),
                                     trained=h,files={'pred.npz':result,'addr.pth':sha(path)}))
    log(root,'complete',primary=stats[plan['primary']],base=stats['original'],sha=result)


if __name__=='__main__':
    import msvcrt
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--smoke',action='store_true');ap.add_argument('--resume',action='store_true');args=ap.parse_args()
    if args.smoke:run(**vars(args));raise SystemExit
    args.root.mkdir(exist_ok=args.resume);check(not (args.root/'COMPLETE.json').exists(),'Duplicate')
    with (args.root/'lock').open('a+b') as f:
        f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        try:run(**vars(args))
        except Exception as exc:log(args.root,'failed',message=str(exc)[:400]);raise
        finally:f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
