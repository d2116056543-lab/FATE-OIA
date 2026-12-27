"""Preflight the spatial bridge without fitting any output calibrator or touching test labels."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import ci33_bridge as bridge
from ci33_full_verify import check, read, audit
from ci33_tail_trial import setup, batches, model, truth, log, atomic, object_sha256, digest_state
from ci33_mid_probe import half_membership, prepare, shuffled


PLAN=dict(samples=1920,per_half=960,batch=30,seed=62453,layer=7,modes=['spatial','static','shuffled','conditional_sham'],
          objective='complete paired CI33 loss at zero injection',min_stability=.25,
          primary='spatial',development_used=False,feature_cache=False,models=1)


def partition(data):
    ds,fit,_,_,_,groups=prepare(data);part=half_membership(groups,fit)
    halves=[shuffled(np.flatnonzero(part==i).tolist(),PLAN['seed']+i)[:960] for i in range(2)]
    check(not set(groups[halves[0]])&set(groups[halves[1]]),'Gradient half overlap')
    return [i for j in range(32) for h in halves for i in h[j*30:j*30+30]]


@torch.no_grad()
def maps_for(probes,mid,ids):
    true=probes[0](mid);sham=probes[1](mid)['spatial'];d=true['spatial']
    # Equalize total amplitude independently for each image and view, without swapping labels.
    sham=sham*(d.norm(dim=(1,2),keepdim=True)/sham.norm(dim=(1,2),keepdim=True).clamp_min(1.e-9))
    return torch.stack((d,true['static'],bridge.permute(d,ids),sham))


def gradient(p,probes,batch,ids,micro,verify,collect=None):
    records=[];ctxs=[];y=truth(batch).to(p.device);y=torch.cat((y,y[:,model.psf.dual.FLIP]))
    g=torch.as_tensor(p.gid[ids],device=p.device).repeat(2);k=len(probes[0].index) if probes else 0
    check(k>0 or collect is not None,'Missing probe and collector')
    with torch.no_grad():
        for rgb in batch['image'].split(micro):
            x=rgb.to(p.device);x=torch.cat((x,x.flip(-1)));ctx=bridge.prefix(p,x)
            raw=bridge.suffix(p,ctx,ctx[2]);ctxs.append(ctx);records.append(model.compact(p,raw))
            if verify:check(torch.equal(raw,p.mod.driver.encode(p.backbone,x,p.mod.source)),'Baseline drift')
            del x,raw
    seeds,values=model.adjoints(p,records,y,g,lambda total,r:(total,))
    total=torch.zeros(4,k,384,device=p.device);pos=0
    for ctx,ref,coeff in zip(ctxs,records,seeds):
        n=len(ctx[2])//2;ix=ids[pos:pos+n];pos+=n
        if probes:maps=maps_for(probes,ctx[1],ix)
        if verify and probes:
            norm=maps.norm(dim=(2,3));torch.testing.assert_close(norm,norm[:1].expand_as(norm),atol=1.e-4,rtol=2.e-5)
            check(maps.mean(2).abs().max()<2.e-6,'Nonzero image offset')
        h=ctx[2].detach().requires_grad_();out=model.compact(p,bridge.suffix(p,ctx,h))
        if verify:check(all(torch.equal(a,b) for a,b in zip(out,ref)),'Gradient replay changed')
        active=[(v,d) for v,d in zip(out,coeff[0]) if d is not None and v.requires_grad]
        a,d=zip(*active);dh=torch.autograd.grad(a,h,d)[0][:,5:]
        if collect is not None:collect(ctx,dh,ix,verify and pos==n)
        if not probes:
            del h,dh,out,active,a,d
            continue
        # At W=0, all four interventions share exactly the same hidden-state derivative.
        # Only the map-to-weight pullback differs. This is not true at a finite update.
        with torch.autocast('cuda',enabled=False):
            local=maps.flatten(1,2).transpose(1,2)@dh.flatten(0,1);total+=local
        if verify and pos==n:
            w=torch.zeros_like(total[0],requires_grad=True);z=bridge.inject(ctx[2],maps[0],w)
            direct=torch.autograd.grad(z[:,5:],w,dh)[0]
            torch.testing.assert_close(local[0],direct,atol=2.e-5,rtol=2.e-4)
        del h,dh,maps,out,active,a,d
    check(pos==len(ids) and torch.isfinite(total).all() and (k==0 or (total.flatten(1).norm(dim=1)>0).all()),'Broken derivative')
    return total,float(values[0])


def summarize(g):
    a,b=g.double()/32;u=F.normalize(a.flatten(1));v=F.normalize(b.flatten(1));sim=u@v.T
    check(torch.isfinite(sim).all(),'Unstable statistics')
    self_sim=(F.normalize(a,dim=-1)*F.normalize(b,dim=-1)).sum(-1)
    report=dict(stability=sim.diag().tolist(),per_channel=self_sim.tolist(),cross=sim.tolist(),
                avg_grad_norm=((a+b)/2).flatten(1).norm(dim=-1).tolist(),
                spatial_heldout_descent=((u@b[0].flatten()+v@a[0].flatten())/2).tolist())
    return report


def run(data,mid,root,micro,smoke,resume):
    torch.set_num_threads(3);torch.set_float32_matmul_precision('high')
    check(30%micro==0 and torch.cuda.is_bf16_supported(),'Need BF16 and valid batch size')
    gate=read(mid/'gate.json');plan=dict(PLAN,channels=gate['spatial'],micro=micro)
    if not gate['spatial']:
        print('NO_ELIGIBLE_CHANNELS');return
    order=partition(data);p=setup(data,'cuda');probes=[bridge.load_maps(mid,'cuda',sham) for sham in (False,True)]
    check(len(order)==len(set(order))==1920 and not set(order)&set(p.cal),'Calibration overlap')
    meta=dict(plan=plan,gate=audit.sha(mid/'gate.json'),weights=p.digest,order=object_sha256(order),
              maps=[digest_state(v.state_dict()) for v in probes],torch=str(torch.__version__),
              sources={k:audit.sha(Path(__file__).with_name(k)) for k in ['ci33_bridge.py','ci33_bridge_trial.py',
                       'ci33_mid_gate.py','ci33_mid_probe.py','ci33_tail.py','ci33_tail_trial.py','ci33_psf.py']})
    ident=meta['identity']=object_sha256(meta);start=0;grad=torch.zeros(2,4,len(gate['spatial']),384,device='cuda')
    path=root/'sketch.pth'
    if not smoke:
        if resume:
            check(read(root/'manifest.json')==meta,'Resume mismatch')
            if path.exists():
                ck=torch.load(path,weights_only=True,map_location='cpu');start=ck['step']
                check(ck['identity']==ident and 0<start<=64 and start%8==0,'Stale sketch');grad.copy_(ck['sum'])
        else:atomic(root/'manifest.json',meta)
        log(root,'init',identity=ident,start=start)
    for i,(batch,ids) in enumerate(batches(p.ds,order[30*start:],30,0),start+1):
        t,loss=gradient(p,probes,batch,ids,micro,i==start+1);grad[(i-1)%2]+=t
        if smoke:print('BRIDGE_SMOKE_OK',loss,t.flatten(1).norm(dim=-1).tolist(),torch.cuda.max_memory_reserved()//2**20);return
        if i==start+1 or i%8==0:log(root,'gradient',step=i,n=i*30,loss=loss,peak_mib=torch.cuda.max_memory_reserved()//2**20)
        if i%8==0:atomic(path,dict(identity=ident,step=i,sum=grad.cpu()))
    result=summarize(grad);descent=result['spatial_heldout_descent']
    gates=dict(enough_channels=gate['spatial_screen'],stable=result['stability'][0]>=PLAN['min_stability'],
               location=descent[0]>max(descent[2],0.),specific=descent[0]>descent[3],dynamic=descent[0]>descent[1])
    check(digest_state(p.net.state_dict())==p.digest,'Task drift')
    result.update(identity=ident,n=1920,gates=gates,screen=all(gates.values()),sketch=audit.sha(path),
                  caveat='Training-side first-order diagnostic only, no label-dependent prediction or F1 gain.')
    atomic(root/'COMPLETE.json',result);log(root,'complete',gates=gates,stability=result['stability'],descent=descent)


if __name__=='__main__':
    import msvcrt
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--mid',type=Path,required=True);ap.add_argument('--micro',type=int,default=3)
    ap.add_argument('--smoke',action='store_true');ap.add_argument('--resume',action='store_true');a=ap.parse_args()
    if a.smoke:run(**vars(a));raise SystemExit
    a.root.mkdir(exist_ok=a.resume);check(not (a.root/'COMPLETE.json').exists(),'Already finished')
    with (a.root/'lock').open('a+b') as f:
        f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        try:run(**vars(a))
        except Exception as exc:log(a.root,'failed',message=str(exc)[:420]);raise
        finally:f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
