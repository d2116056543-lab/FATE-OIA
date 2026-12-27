"""Train five reason-only linear probes in one pass, then intervene on the frozen action queries."""
import argparse
import math
from pathlib import Path
import numpy as np
import torch
import ci33_zero as method
import ci33_null_trial as prior
from ci29_parent import prepare, check, sha, read
from ci33_trial import encode
from fate_oia.engine.ci26_base import OrderedImages, atomic, log, digest_state, object_sha256, truth
from fate_oia.engine.ci27_replay import atomic_npz
from fate_oia.engine.train_ci26 import shuffled, check_batch_names


def run(root, smoke, resume):
    p=prepare('pilot'); h,spec=prior.restore(p); plan=method.PLAN; seed=plan['seed']
    ids=shuffled(p.fit,seed); names=[p.ds.samples[i].file_name for i in ids]
    fit=np.asarray([p.ds.samples[i].action+p.ds.samples[i].reason for i in ids],dtype=np.int64)
    groups=np.asarray(p.groups)
    check(not set(groups[p.fit]) & set(groups[[*p.cal,*p.outer]]) and not set(groups[p.cal])&set(groups[p.outer]),'Prefix leak')
    check(len(set(names))==len(ids)==11646 and len(p.cal)==1312 and len(p.outer)==3124,'Split drift')
    probe=method.Probes(fit[:,13:]).cuda(); opt=torch.optim.AdamW(probe.parameters(),lr=plan['lr'],weight_decay=plan['wd'])
    # Match the original pilot kernel dispatch. All head calls use no_grad, and only probes enter AdamW.
    h.requires_grad_(True)
    check(not h.training and not set(h.parameters())&set(probe.parameters()),'Parent shared')
    parent=Path('..')/prior.PARENT
    check(sha(parent/'pred.npz')==read(parent/'COMPLETE.json')['files']['pred.npz'],'Parent archive')
    with np.load(parent/'pred.npz',allow_pickle=False) as f:
        np.testing.assert_array_equal(f['names'],p.names);np.testing.assert_array_equal(f['y'],p.y)
        base=np.stack((f['paired_native'],f['paired_flip']),1)
    m=dict(plan=plan,weight=prior.WEIGHT,parent=prior.IDENTITY,public=p.public,spec=spec,init=digest_state(probe.state_dict()),
           inventory=method.inventory(fit),order=object_sha256(ids),split=[object_sha256(list(x)) for x in (p.fit,p.cal,p.outer)],
           source={f.name:sha(f) for f in sorted(Path(__file__).parent.glob('*.py'))})
    ident=m['identity']=object_sha256(m); path=root/'last.pth'; pos=step=0
    if not smoke:
        if resume:
            check(m==read(root/'manifest.json'),'Resume mismatch')
            if path.exists():
                ck=torch.load(path,map_location='cpu',weights_only=True);check(ck['identity']==ident,'Wrong weights')
                step=ck['step'];pos=ck['pos'];probe.load_state_dict(ck['probe']);opt.load_state_dict(ck['opt'])
        else:
            atomic(root/'manifest.json',m)
        log(root,'init',identity=ident,resume=pos)
    loader=OrderedImages(p.ds,p.cfg,30,0 if smoke else 4,seed)
    for b in loader.order(ids[pos:]):
        n=check_batch_names([b],names,pos);step+=1
        target=truth(b).cuda().float()[:,13:];np.testing.assert_array_equal(target.cpu().numpy(),fit[pos:pos+n,13:])
        target=torch.cat([target,target[:,method.FLIP]])
        rgb=b['image'].cuda(non_blocking=True);raw=encode(p,rgb)
        s,hr,avg=method.read_features(p,h,raw);del s,raw
        opt.zero_grad(set_to_none=True);v=probe(hr,avg,target)
        check(torch.isfinite(v).all(),'Loss');v.sum().backward()
        for par in probe.parameters():
            check(par.grad is not None and torch.isfinite(par.grad).all(),'Probe gradient')
        if step==1:
            q=probe(hr,avg).detach();torch.testing.assert_close(q[:,0],q[:,6]);torch.testing.assert_close(q[:,0],q[:,5])
            check(probe.local.grad.flatten(1).norm(dim=1).min()>0 and probe.global_w.grad.flatten(1).norm(dim=1).min()>0,'Inactive probe')
        opt.param_groups[0]['lr']=plan['lr']*min(1.,step/12)*(.55+.45*math.cos(math.pi*max(0.,step-12)/377))
        opt.step();pos+=n
        if smoke:break
        if step==1 or step%50==0 or pos==len(ids):
            atomic(path,dict(identity=ident,step=step,pos=pos,probe=probe.state_dict(),opt=opt.state_dict()))
            log(root,'fit',step=step,n=pos,loss=v.detach().tolist(),peak_mib=torch.cuda.max_memory_reserved()//2**20)
    if not smoke:
        check(pos==len(ids) and step==389,'Coverage')
        ck=torch.load(path,map_location='cpu',weights_only=True);check(ck['step']==389,'Probe checkpoint')
        check(digest_state(ck['probe'])==digest_state(probe.state_dict()),'Restore drift');probe.load_state_dict(ck['probe'])
    frozen_probe=digest_state(probe.state_dict());probe.eval(); rows={}
    with torch.no_grad():
        loader=OrderedImages(p.eval_ds,p.cfg,30,0 if smoke else 3,seed+1)
        for part,indices in [('outer',p.outer[:30])] if smoke else [('cal',p.cal),('outer',p.outer)]:
            names=[p.ds.samples[j].file_name for j in indices];pos=0
            labels=np.asarray([p.ds.samples[i].action+p.ds.samples[i].reason for i in indices],bool)
            rows[part+'_names']=np.asarray(names);rows[part+'_y']=labels
            for b in loader.order(indices):
                n=check_batch_names([b],names,pos);np.testing.assert_array_equal(truth(b).numpy(),labels[pos:pos+n])
                raw=encode(p,b['image'].cuda(non_blocking=True));s,hr,avg=method.read_features(p,h,raw);del raw
                pred=probe(hr,avg);out=method.intervene(p,h,s,pred);del s
                for k,x in out.items():
                    value=torch.stack(x.chunk(2),1).cpu().numpy();rows.setdefault(part+'_'+k,[]).append(value)
                    if k=='views' and part=='outer':np.testing.assert_array_equal(value,base[pos:pos+n])
                pos+=n
                if smoke:
                    print('TRAIN_OK',ident,v.tolist(),pred.shape,flush=True);return
                if pos==30 or pos%900==0 or pos==len(indices):log(root,part,n=pos)
            check(pos==len(indices),'Evaluation coverage')
    check(digest_state(h.state_dict())==prior.WEIGHT and digest_state(probe.state_dict())==frozen_probe and
          digest_state(p.backbone.state_dict())==p.public and not any(t.grad is not None for t in h.parameters()),'Frozen drift')
    files={k:np.concatenate(v) if isinstance(v,list) else v for k,v in rows.items()}
    result=atomic_npz(root/'pred.npz',**files)
    atomic(root/'COMPLETE.json',dict(identity=ident,n=pos,steps=step,exact=True,scores={},trained=frozen_probe,
                                     files={'pred.npz':result},checkpoint=sha(path)))
    log(root,'complete',sha=result,identity=ident)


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
