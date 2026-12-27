"""Matched repeat of Orbit with a single per-anchor correction for both input views."""
import argparse
from pathlib import Path
import numpy as np
import torch
import ci33_orbit_trial as v1
from ci33_orbit_mirror import corrected, core, audit
import ci33_protobank as proto
from ci33_mid_probe import prepare, read, atomic, log, check, batches, digest_state, object_sha256, shuffled, atomic_npz


def context(p, raw, pars):
    s=core.context(p,raw,pars)
    s['legacy_base']=s['base'];s['base']=corrected(s)
    return s


@torch.no_grad()
def observe(p,s,nets,legacy):
    out=v1.observe(p,s,nets)
    # Replaying the old, faulty path with the ACTUAL opposite-view delta is a
    # positive control for the diagnosis, never an option for model selection.
    a=legacy['act']['orbit'];m=p.net['detail'];n=len(s['dx'])//2
    shift,h,_=core.response(m,s,core.address(s,a,'orbit'));delta=core.deployment(p,s,shift)[1]
    old=dict(s,base=s['legacy_base']);orig,dx=core.allocate(old,legacy['exp']['orbit'],h,'orbit')
    out['legacy_reasons']=(orig+core.extra_message(p,s,delta))[:n].cpu().numpy()
    out['legacy_dx_mirror']=s['dx'][n:].cpu().numpy()
    for k in ('plain','opposite'):
        cf,_,_=core.response(m,s,core.address(s,a,k))
        out['same_'+k]=torch.stack(cf.chunk(2),1).cpu().numpy()
    return out


def run(data,root,smoke=False,resume=False):
    old=data/'ci33_orbit01';done=read(old/'COMPLETE.json');check(done['identity']==audit.ID and
        done['checkpoint']==v1.audit.sha(old/'fit.pth') and done['sha']==v1.audit.sha(old/'pred.npz'),'Parent mismatch')
    plan=core.PLAN;torch.manual_seed(plan['seed']);torch.set_num_threads(3);torch.set_float32_matmul_precision('high')
    ds,fit,cal,outer,y,g=prepare(data);order=shuffled(fit,plan['seed']);scan=read(data/'ci27_scan01/data.json')
    check(not set(g[fit])&set(g[cal+outer]) and not set(g[cal])&set(g[outer]),'Prefix leak')
    p=v1.old.rgb.rgb.setup(data,data/'ci33_mid01');p.net.requires_grad_(False);p.backbone.requires_grad_(False)
    pars=v1.old.calibration(data);legacy=v1.build('cuda')[0];gid=np.unique(g,return_inverse=True)[1].reshape(-1)
    legacy.load_state_dict(torch.load(old/'fit.pth',map_location='cpu',weights_only=True)['nets']);legacy.requires_grad_(False).eval()
    nets,opt=v1.build('cuda');meta=read(old/'manifest.json');parent=meta.pop('identity')
    check(parent==audit.ID==object_sha256(meta) and meta['order']==object_sha256(order) and plan==meta['plan'] and
          digest_state(nets.state_dict())==meta['init'] and digest_state(legacy.state_dict())==done['trained'],'Inconsistent starting state')
    bank=proto.Bank(y[fit],g[fit],'cuda');index=np.full(len(y),-1,dtype=int);index[fit]=np.arange(len(fit))
    meta.update(bank=proto.PLAN,folds=object_sha256(bank.fold.tolist()),sham=object_sha256(bank.rand.tolist()))
    for k in ('orbit_mirror','orbit_anchor_trial','protobank','claim_screen'):
        meta['scripts'][k]=v1.audit.sha(Path(__file__).with_name('ci33_'+k+'.py'))
    check(all(v1.audit.sha(Path(__file__).with_name('ci33_'+k+'.py'))==v for k,v in meta['scripts'].items()),'Code drift')
    meta.update(parent=parent,legacy=done['sha'],contract='anchored-both-views-v2',device=torch.cuda.get_device_name(),torch=str(torch.__version__))
    ident=meta['identity']=object_sha256(meta);path=root/'fit.pth';pos=0;totals={}
    if not smoke:
        if resume:
            check(read(root/'manifest.json')==meta and not (root/'COMPLETE.json').exists(),'Identity mismatch')
            state=torch.load(path,weights_only=True,map_location='cpu');pos=state['n']
            check(state['id']==ident and (pos==11646 or 0<pos<11646 and pos%30==0),'Wrong training position')
            nets.load_state_dict(state['nets']);opt.load_state_dict(state['opt']);totals={k:v.cuda() for k,v in state['pairs'].items()}
            for k,v in bank.state.items():v.copy_(state['bank'][k])
            log(root,'resume',n=pos)
        else:atomic(root/'manifest.json',meta);log(root,'init',identity=ident)
    def stream(ids):
        i=0
        for b,ix in batches(ds,ids,30,0):
            np.testing.assert_array_equal(ix,ids[i:i+len(ix)]);i+=len(ix)
            check(all(v1.file_sha256(ds.samples[j].image_path)==scan['hashes'][j] for j in ix),'Image drift')
            raw=v1.old.trial.run4.encode(p,b['image'].cuda());s=context(p,raw,pars);del raw
            yield s,ix
            del s
        check(i==len(ids),'Partial pass')
    def frozen():return digest_state(p.net.state_dict())==meta['weight'] and digest_state(p.backbone.state_dict())==meta['public']
    for t,(s,ix) in enumerate(stream(order[pos:]),pos//30+1):
        check((index[ix]>=0).all(),'Prototype split');bank.add(index[ix],s)
        u=torch.as_tensor(y[ix],device='cuda',dtype=torch.float32);labels=torch.cat((u,u[:,core.PI.tolist()]))
        group=torch.as_tensor(gid[ix],device='cuda').repeat(2)
        stats,pairs,detail=v1.step(p,s,nets,opt,labels,group,t);pos+=len(ix)
        for k,v in pairs.items():totals[k]=totals.get(k,0)+v
        if smoke:
            obs=observe(p,s,nets,legacy);check(frozen(),'Parent drift')
            print('ANCHOR_SMOKE',ident,obs['reasons'].shape,detail,flush=True);return
        del s
        if t==1 or t%20==0 or t==389:
            vals={k:float(v) for k,v in stats.items()};check(np.isfinite(list(vals.values())).all(),'Loss')
            atomic(path,dict(id=ident,n=pos,nets=nets.state_dict(),opt=opt.state_dict(),pairs=totals,bank=bank.state))
            log(root,'fit',n=pos,step=t,loss=vals,probe=detail,peak=torch.cuda.max_memory_reserved()//2**20)
    check(pos==11646 and frozen() and not any(x.grad is not None for x in p.net.parameters()),'Frozen drift')
    nets.eval();trained=digest_state(nets.state_dict())
    frozen_bank=bank.finish();atomic(root/'bank.pth',frozen_bank)
    check(all(torch.equal(nets['act'][k],legacy['act'][k]) for k in core.ACT) and
          all(not torch.equal(nets['exp'][k],legacy['exp'][k]) for k in core.EXP),'Correction did not stay on the intended path')
    log(root,'trained',sha=v1.audit.sha(path),pairs={k:v.tolist() for k,v in totals.items()})
    out={'states':p.net['field'].states.cpu().numpy()}
    with np.load(old/'pred.npz',allow_pickle=False) as prev:
        for part,ids in [('outer',outer),('cal',cal)]:
            rows={};pos=0
            for s,ix in stream(ids):
                for k,v in observe(p,s,nets,legacy).items():rows.setdefault(k,[]).append(v)
                pos+=len(ix);del s
                if pos==30 or pos%600==0 or pos==len(ids):log(root,part,n=pos)
            check(pos==len(ids) and digest_state(nets.state_dict())==trained and frozen(),'Model change')
            out[part+'_names']=np.asarray([ds.samples[i].file_name for i in ids])
            out.update({part+'_'+k:np.concatenate(t) for k,t in rows.items()})
            for k in ('views','names','energy','delta','action','orbit_shift','orbit_change'):
                np.testing.assert_array_equal(out[part+'_'+k],prev[part+'_'+k])
            np.testing.assert_array_equal(out[part+'_legacy_reasons'],prev[part+'_reasons'])
    sha=atomic_npz(root/'pred.npz',**out)
    atomic(root/'COMPLETE.json',dict(identity=ident,trained=trained,fit=11646,n=3124,cal=1312,sha=sha,checkpoint=v1.audit.sha(path),bank=v1.audit.sha(root/'bank.pth')))
    log(root,'complete',sha=sha)


if __name__=='__main__':
    import msvcrt
    a=argparse.ArgumentParser();a.add_argument('--data',type=Path,required=True);a.add_argument('--root',type=Path,required=True)
    a.add_argument('--smoke',action='store_true');a.add_argument('--resume',action='store_true');args=a.parse_args()
    if args.smoke:run(**vars(args));raise SystemExit
    args.root.mkdir(exist_ok=args.resume)
    with (args.root/'lock').open('a+b') as f:
        f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        try:run(**vars(args))
        except Exception as exc:log(args.root,'failed',message=str(exc)[:420]);raise
        finally:f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
