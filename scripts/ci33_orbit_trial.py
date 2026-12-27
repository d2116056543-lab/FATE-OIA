'''One-pass RGB pilot adaptation; paired controls are never averaged at inference.'''
import argparse
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
import ci33_orbit as core
import ci33_pivot_rgb as old
from ci33_mid_probe import shuffled,object_sha256
from ci33_count_rgb import read,log,audit,atomic,atomic_npz,check,digest_state,batches,prepare,file_sha256


def build(device):
    def weights(keys,shape):return nn.ParameterDict({k:nn.Parameter(torch.zeros(*shape,device=device)) for k in keys})
    nets=nn.ModuleDict(dict(act=weights(core.ACT,(2,2,128)),exp=weights(core.EXP,(12,128))))
    opt=torch.optim.AdamW([dict(params=nets[k].parameters(),peak=core.PLAN[name]) for k,name in
                          [('act','action_lr'),('exp','reason_lr')]],weight_decay=core.PLAN['wd'])
    return nets,opt


def step(p,s,nets,opt,y,g,t):
    opt.zero_grad(set_to_none=True);stats={};detail={};pairs={}
    factor=min(t/20,1.)*(.55+.45*math.cos(math.pi*max(t-20,0)/369))
    for group in opt.param_groups:group['lr']=factor*group['peak']
    probe=t in (1,100,300)
    for k in core.ACT:
        loss,h,delta,pair=core.fit_action(p,s,nets['act'][k],k,y,g)
        if k=='orbit':selected=(h,delta)
        loss.backward();stats['a_'+k]=loss.detach();pairs['a_'+k]=pair.detach()
    check(all(v.grad is None for v in nets['exp'].values()),'Unexpected explanation gradient')
    if probe:before={k:v.grad.clone() for k,v in nets['act'].items()}
    for k in core.EXP:
        loss,pair=core.fit_reason(p,s,nets['exp'][k],k,y,g,*selected)
        loss.backward();stats['r_'+k]=loss.detach();pairs['r_'+k]=pair.detach()
    if probe:
        check(all(torch.equal(v.grad,before[k]) for k,v in nets['act'].items()),'Reason-to-action gradient leak')
        detail={k:float(v.grad.norm()) for k,v in nets.named_parameters()}
        detail['conditional']=float(nets['act']['orbit'].grad[1].norm())
        check(all(0<v<math.inf for v in detail.values()),'Dead or non-finite path')
    for v in nets.parameters():nn.utils.clip_grad_norm_([v],1.,error_if_nonfinite=True)
    opt.step();return stats,pairs,detail


@torch.no_grad()
def observe(p,s,nets):
    pair=lambda x:torch.stack(x.chunk(2),1).cpu().numpy()
    m=p.net['detail'];n=len(s['live'])//2
    out=dict(views=pair(s['ref']['z']),energy=pair(s['ref']['energy']),delta=s['dx'][:n].cpu().numpy())
    for k in core.ACT:
        q=core.address(s,nets['act'][k],k);shift,h,att=core.response(m,s,q)
        check((att.gt(0).sum(-1)==96).all(),'Action budget')
        out[k+'_shift']=pair(shift);out[k+'_change']=pair((att.gt(0)&s['aux']['aa'][:,2:].eq(0)).sum(-1).byte())
        if k=='orbit':
            selected=h;deployed,delta=core.deployment(p,s,shift)
            out['action']=deployed[:n].cpu().numpy()
            out['static_shift']=pair(core.response(m,s,core.address(s,nets['act'][k],k,True))[0])
    for k in core.EXP:
        new,dx=core.allocate(s,nets['exp'][k],selected,k)
        out[k+'_update']=dx[:n].cpu().numpy()
        if k=='orbit':out['reasons']=(new+core.extra_message(p,s,delta))[:n].cpu().numpy()
        def mass(v):return (torch.nn.functional.softplus(v)*s['weight']).reshape(-1,4,3).sum(2)
        torch.testing.assert_close(mass(s['evidence']),mass(new),rtol=0,atol=2.e-12)
    return out


def run(data,root,smoke,resume):
    plan=core.PLAN;torch.manual_seed(plan['seed']);torch.set_num_threads(3);torch.set_float32_matmul_precision('high')
    ds,fit,cal,outer,y,groups=prepare(data);order=shuffled(fit,plan['seed']);scan=read(data/'ci27_scan01/data.json')
    check(not set(groups[fit]) & set(groups[cal+outer]) and not set(groups[cal]) & set(groups[outer]),'Prefix leak')
    p=old.rgb.rgb.setup(data,data/'ci33_mid01');p.net.requires_grad_(False);p.backbone.requires_grad_(False)
    public=read(data/'ci29_ci33fine01/manifest.json')['frozen'];pars=old.calibration(data)
    nets,opt=build('cuda');gid=np.unique(groups,return_inverse=True)[1].reshape(-1)
    meta=dict(plan=plan,weight=old.PLAN['weight'],public=public,order=object_sha256(order),
              init=digest_state(nets.state_dict()),device=torch.cuda.get_device_name(),torch=str(torch.__version__),
              scripts={k:audit.sha(Path(__file__).with_name('ci33_'+k+'.py')) for k in ('orbit','orbit_trial','pivot_rgb','witness','increment')})
    meta['identity']=object_sha256(meta);ident=meta['identity'];pos=0;totals={};path=root/'fit.pth'
    if not smoke:
        if resume:
            check(read(root/'manifest.json')==meta and not (root/'COMPLETE.json').exists(),'Wrong resume')
            state=torch.load(path,weights_only=True,map_location='cpu');pos=state['n']
            check(state['id']==ident and (pos==11646 or 0<pos<11646 and pos%30==0),'Invalid checkpoint')
            nets.load_state_dict(state['nets']);opt.load_state_dict(state['opt']);totals={k:v.cuda() for k,v in state['pairs'].items()}
            log(root,'resume',n=pos)
        else:atomic(root/'manifest.json',meta);log(root,'init',identity=ident)
    def stream(ids):
        i=0
        for b,ix in batches(ds,ids,30,0):
            np.testing.assert_array_equal(ix,ids[i:i+len(ix)]);i+=len(ix)
            check(all(file_sha256(ds.samples[j].image_path)==scan['hashes'][j] for j in ix),'Image drift')
            raw=old.trial.run4.encode(p,b['image'].cuda());s=core.context(p,raw,pars);del raw
            yield s,ix
            del s
        check(i==len(ids),'Partial input')
    for t,(s,ix) in enumerate(stream(order[pos:]),pos//30+1):
        u=torch.as_tensor(y[ix],device='cuda',dtype=torch.float32);labels=torch.cat((u,u[:,core.PI.tolist()]))
        g=torch.as_tensor(gid[ix],device='cuda').repeat(2)
        stats,pairs,detail=step(p,s,nets,opt,labels,g,t);pos+=len(ix)
        for k,v in pairs.items():totals[k]=totals.get(k,0)+v
        if smoke:
            obs=observe(p,s,nets);print('ORBIT_OK',ident,detail,obs['action'].shape,torch.cuda.max_memory_reserved()//2**20,flush=True);return
        del s
        if t==1 or t%20==0 or t==389:
            values={k:float(v) for k,v in stats.items()};check(np.isfinite(list(values.values())).all(),'Loss')
            atomic(path,dict(id=ident,n=pos,nets=nets.state_dict(),opt=opt.state_dict(),pairs=totals))
            log(root,'fit',n=pos,step=t,loss=values,probe=detail,peak=torch.cuda.max_memory_reserved()//2**20)
    def frozen():return digest_state(p.net.state_dict())==meta['weight'] and digest_state(p.backbone.state_dict())==public
    check(pos==11646 and frozen() and not any(x.grad is not None for x in p.net.parameters()),'Frozen path drift')
    nets.eval();trained=digest_state(nets.state_dict());check(trained!=meta['init'],'No training')
    out={'states':p.net['field'].states.cpu().numpy()};log(root,'trained',sha=audit.sha(path),pairs={k:v.tolist() for k,v in totals.items()})
    for part,ids in [('outer',outer),('cal',cal)]:
        rows={};pos=0
        for s,ix in stream(ids):
            for k,v in observe(p,s,nets).items():rows.setdefault(k,[]).append(v)
            pos+=len(ix);del s
            if pos==30 or pos%600==0 or pos==len(ids):log(root,part,n=pos)
        check(pos==len(ids) and digest_state(nets.state_dict())==trained and frozen(),'Partial or altered evaluation')
        out[part+'_names']=np.asarray([ds.samples[i].file_name for i in ids])
        out.update({part+'_'+k:np.concatenate(t) for k,t in rows.items()})
    sha=atomic_npz(root/'pred.npz',**out)
    atomic(root/'COMPLETE.json',dict(identity=ident,trained=trained,fit=11646,n=3124,cal=1312,sha=sha,checkpoint=audit.sha(path)))
    log(root,'complete',sha=sha)


if __name__=='__main__':
    import msvcrt
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--smoke',action='store_true');ap.add_argument('--resume',action='store_true');a=ap.parse_args()
    if a.smoke:run(**vars(a));raise SystemExit
    a.root.mkdir(exist_ok=a.resume)
    with (a.root/'lock').open('a+b') as f:
        f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        try:run(**vars(a))
        except Exception as exc:log(a.root,'failed',message=str(exc)[:420]);raise
        finally:f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
