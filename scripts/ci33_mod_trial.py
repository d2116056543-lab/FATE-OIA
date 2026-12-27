"""One shared RGB pass for spatial writes and sensitivity-guided multiplicative modulation."""
import argparse
from pathlib import Path
import torch
from torch.nn import functional as F
import ci33_bridge_trial as old
import ci33_modulation as mod
from ci33_full_verify import audit, check, read
from ci33_tail_trial import setup, batches, log, atomic, object_sha256, digest_state


PLAN=dict(rank=16,half=960,groups=2,step=30,min_overlap=.65,min_cosine=.40,layer=7,center='per view after product',
          uses_test=False,features_saved=False,models=1,seed=62453,secondary='centered spatial derivative covariance',
          gradient='batch objective wrt raw residual stream before block 8; separate view moments',
          scope='First order only. The full parent and the probes have seen training labels. Not validation F1.')


class Collector:
    def __init__(self,probes,device):
        self.probes=probes;self.half=0;self.device=device
        k=probes[0].weight.shape[0];self.keys=['true','sham']+(['shuffled'] if probes[0].spatial.any() else [])
        self.arrays={'cov':torch.zeros(2,384,384,device=device,dtype=torch.float64),
                     'patch_cov':torch.zeros(2,384,384,device=device,dtype=torch.float64),
                     'linear':torch.zeros(2,k,384,device=device)}
        for name in self.keys:self.arrays[name]=torch.zeros(2,k,384,384,device=device)

    def __call__(self,ctx,dh,ids,verify):
        mid=ctx[1].detach().float();half=self.half;dh=dh.detach().float()
        check(torch.isfinite(dh).all(),'Nonfinite derivative')
        # The 2 views stay in the same source half. They are not independent samples.
        g=dh.mean(1).double();self.arrays['cov'][half]+=g.T@g
        # The primary basis uses an image-average derivative. The actual centered write
        # annihilates that constant component, so audit its orthogonal complement too.
        gc=mod.centered(dh).flatten(0,1)
        self.arrays['patch_cov'][half]+=(gc.T@gc).double()/dh.shape[1]
        del gc
        terms=mod.conditions(mid,self.probes,ids)
        old_precision=torch.get_float32_matmul_precision()
        try:
            if verify:torch.set_float32_matmul_precision('highest')
            for name,e in terms.items():
                m,l=mod.moments(mid,dh,e);self.arrays[name][half]+=m
                if name=='true':self.arrays['linear'][half]+=l
                if verify:
                    u=mod.random_basis(384,PLAN['rank']).to(device=mid.device,dtype=mid.dtype)
                    for add in (False,True):
                        w=torch.zeros(e.size(-1),u.size(-1),device=mid.device,requires_grad=True)
                        v=mod.write(ctx[2],mid,e,u,w,add)
                        check(torch.equal(v,ctx[2]),'Original residual changed at zero')
                        actual=torch.autograd.grad(v[:,5:],w,dh)[0];est=mod.recover(m,l,u,add)
                        err=float((actual-est).norm()/actual.norm().clamp_min(1.e-15))
                        check(err<.0002 and actual.norm()>0,'Invalid contraction: '+str(err))
                    if name=='shuffled':
                        torch.testing.assert_close(e.sort(1).values,terms['true'].sort(1).values,atol=0,rtol=0)
        finally:
            if verify:torch.set_float32_matmul_precision(old_precision)


def summarize(arrays,spatial):
    vals={k:v.cpu().double() for k,v in arrays.items()};cov=vals['cov'];r=PLAN['rank']
    ua,va=mod.basis(cov[0],r);ub,vb=mod.basis(cov[1],r);u,v=mod.basis(cov.sum(0),r)
    pc=vals['patch_cov'];pa,fa=mod.basis(pc[0],r);pb,fb=mod.basis(pc[1],r);pu,fp=mod.basis(pc.sum(0),r)
    overlap=mod.overlap(ua,ub);rand=mod.random_basis(384,r)
    def gradient(basis,name):
        m=vals[name] if name in ('sham','shuffled') else vals['true']
        return torch.stack([mod.recover(a,b,basis,name=='add') for a,b in zip(m,vals['linear'])])/32
    def stats(a):
        x=a.flatten(1);norm=x.norm(dim=1);check((norm>0).all() and torch.isfinite(x).all(),'Null gradient')
        return dict(cosine=float(F.cosine_similarity(x[:1],x[1:],eps=1.e-20)),norm=norm.tolist(),
                    descent=float((x[0]*x[1]).sum()/norm.mean()))
    rows={};directions={}
    for name in ['true','sham','random','add','local_basis','local_sham']+(['shuffled','local_shuffled'] if 'shuffled' in vals else []):
        bases=[rand]*3 if name=='random' else [u,ua,ub]
        if name.startswith('local_'):bases=[pu,pa,pb]
        source={'local_basis':'true','local_sham':'sham','local_shuffled':'shuffled'}.get(name,name)
        a,b,c=[gradient(q,source) for q in bases];rows[name]=dict(full=stats(a),basis_a=stats(b),basis_b=stats(c))
        directions[name]=-F.normalize(a.mean(0).flatten(),dim=0,eps=1.e-20).reshape_as(a[0]).float()
    gates=dict(stable_basis=overlap>=PLAN['min_overlap'],same_coordinates=rows['true']['full']['cosine']>=PLAN['min_cosine'],
               opposite_half=all(rows['true'][k]['descent']>0 for k in ('basis_a','basis_b')))
    rep=dict(agop_overlap=overlap,captured=[va,vb,v],directions=rows,gates=gates,screen=all(gates.values()))
    local=rows['local_basis'];pcsum=pc.sum(0)
    rep['centered_audit']=dict(overlap=mod.overlap(pa,pb),common=mod.overlap(u,pu),captured=[fa,fb,fp],
        primary_capture=float(((pcsum@u)*u).sum()/pcsum.trace()),
        spatial_energy_fraction=float(pcsum.trace()/(pcsum.trace()+cov.sum(0).trace())),
        screen=mod.overlap(pa,pb)>=PLAN['min_overlap'] and local['full']['cosine']>=PLAN['min_cosine']
               and all(local[k]['descent']>0 for k in ('basis_a','basis_b')))
    if spatial is not None:
        record=old.summarize(spatial.cpu());d=record['spatial_heldout_descent']
        record['gates']=dict(enough_channels=spatial.shape[2]>=5,stable=record['stability'][0]>=.25,
                             location=d[0]>max(0.,d[2]),specific=d[0]>d[3],dynamic=d[0]>d[1])
        record['screen']=all(record['gates'].values());rep['bridge']=record
    return rep,dict(basis=u.float(),random=rand.float(),local=pu.float(),direction=directions)


def run(data,mid,root,micro,smoke,resume):
    torch.set_num_threads(3);torch.set_float32_matmul_precision('high')
    check(30%micro==0 and torch.cuda.is_bf16_supported(),'Invalid micro or device')
    gate=read(mid/'gate.json');channels,_=mod.select(gate);spatial=gate['spatial']
    check(len(channels)>0,'No admitted channels for modulation')
    order=old.partition(data);p=setup(data,'cuda');n=len(channels)
    check(len(order)==len(set(order))==1920 and not set(order)&set(p.cal),'Data overlap')
    collectors=[mod.evidence(mid,sham).cuda() for sham in (False,True)]
    legacy=[old.bridge.load_maps(mid,'cuda',sham) for sham in (False,True)] if spatial else []
    col=Collector(collectors,'cuda');extra=torch.zeros(2,4,len(spatial),384,device='cuda') if spatial else None
    modules=['ci33_mod_trial.py','ci33_modulation.py','ci33_bridge_trial.py','ci33_bridge.py','ci33_mid_signal.py',
             'ci33_mid_gate.py','ci33_mid_probe.py','ci33_tail_trial.py','ci33_tail.py','ci33_psf.py']
    m=dict(plan=PLAN,channels=channels.tolist(),spatial=spatial,micro=micro,weight=p.digest,gate=audit.sha(mid/'gate.json'),
           order=object_sha256(order),parameters=16*n,torch=str(torch.__version__),device=torch.cuda.get_device_name(),
           probes=[digest_state(h.state_dict()) for h in collectors+legacy],sources={f:audit.sha(Path(__file__).with_name(f)) for f in modules})
    ident=m['identity']=object_sha256(m);start=0;path=root/'sketch.pth'
    if not smoke:
        if resume:
            check(read(root/'manifest.json')==m,'Changed experiment')
            if path.exists():
                ck=torch.load(path,weights_only=True,map_location='cpu');start=ck['step']
                check(ck['identity']==ident and 0<start<=64 and start%8==0,'Wrong journal')
                for k,t in col.arrays.items():t.copy_(ck['arrays'][k])
                if spatial:extra.copy_(ck['spatial'])
                del ck
        else:atomic(root/'manifest.json',m)
        log(root,'init',identity=ident,start=start,channels=m['channels'])
    for j,(batch,ids) in enumerate(batches(p.ds,order[30*start:],30,0),start+1):
        col.half=(j-1)%2
        grad,loss=old.gradient(p,legacy,batch,ids,micro,j==start+1,col)
        if spatial:extra[col.half]+=grad
        if smoke:
            print('MOD_SMOKE_OK',loss,torch.cuda.max_memory_reserved()//2**20,{k:float(v.norm()) for k,v in col.arrays.items()});return
        if j==start+1 or j%8==0:log(root,'gradient',step=j,n=30*j,loss=loss,peak_mib=torch.cuda.max_memory_reserved()//2**20)
        if j%8==0:atomic(path,dict(step=j,identity=ident,arrays={k:t.cpu() for k,t in col.arrays.items()},spatial=extra.cpu() if spatial else None))
    check(digest_state(p.net.state_dict())==p.digest,'Task drift')
    report,state=summarize(col.arrays,extra);atomic(root/'directions.pth',dict(identity=ident,**state))
    report.update(identity=ident,n=1920,files={k:audit.sha(root/k) for k in ['sketch.pth','directions.pth']},scope=PLAN['scope'])
    atomic(root/'COMPLETE.json',report);log(root,'complete',overlap=report['agop_overlap'],gates=report['gates'],screen=report['screen'])


if __name__=='__main__':
    import msvcrt
    parser=argparse.ArgumentParser();parser.add_argument('--data',type=Path,required=True);parser.add_argument('--mid',type=Path,required=True)
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--micro',type=int,default=3)
    parser.add_argument('--smoke',action='store_true');parser.add_argument('--resume',action='store_true');a=parser.parse_args()
    if a.smoke:run(**vars(a));raise SystemExit
    a.root.mkdir(exist_ok=a.resume);check(not (a.root/'COMPLETE.json').exists(),'Already completed')
    with (a.root/'lock').open('a+b') as f:
        f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        try:run(**vars(a))
        except Exception as exc:log(a.root,'failed',message=str(exc)[:420]);raise
        finally:f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
