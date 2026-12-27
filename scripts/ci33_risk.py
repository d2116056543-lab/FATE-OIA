"""Training-only signed intervention envelope. Test-time computation stays unchanged."""
import numpy as np
import torch
from torch.nn import functional as F
import ci33_align as align
import ci33_witness as old
from ci29_parent import check


ARMS=('original','write','net','role','unstrat','permuted','direction')
DIR=ARMS[-3:]
PLAN=dict(parent=old.PLAN,primary='direction',controls=['original','write','unstrat','permuted','direction'],
          start=390,arms=list(ARMS),scale=6.,strength=.25,prior_clip=3.5,minimum=20,secondary=.5,
          selection='epoch 4 only; no selection on test; same frozen lateral mass parameters',
          score='net/role stress on terminal BCE only; rank on factual signed output; stop terminal R to A',
          permutation='preserve action, label and orientation; cycle by half the bucket among distinct prefixes if possible',
          gate='direction only: both splits higher action and nonlower reason macro vs original, matched A>=4 R>=0, '
               'A>=write, beats unstrat and permuted on A and mixed recall, common net positive, '
               'silent lateral net positive and reported lateral >=-4, abs rate<=.0015, raw reason >=write; '
               'outer A>=8 and prefix p<.05 vs original. No promotion of a posthoc best control.')


def strata(labels):
    y=np.asarray(labels,dtype=bool);check(y.ndim==2 and y.shape[1]==25,'Expected action and reason bits')
    own=np.eye(4,dtype=int)[old.OWNER];s=y[:,4:19]@own[:15]>0;r=y[:,19:]@own[15:]>0
    mask=np.stack((~(s|r),s|r,r,s,np.ones_like(s)),2)
    counts=np.stack([(mask&(y[:,:4,None]==bit)).sum(0) for bit in (0,1)],2)
    counts[2:]=counts[2:].sum(0)
    beta=np.log((counts[...,1]+1)/(counts[...,0]+1)).clip(-PLAN['prior_clip'],PLAN['prior_clip'])
    valid=counts.min(-1)>=PLAN['minimum'];valid[:,:2]=True
    weight=(mask[:,:,2:4]&valid[:,2:4]).any(2).mean(0);weight[2:]=weight[2:].mean()
    return dict(counts=counts.tolist(),beta=beta.tolist(),valid=valid.tolist(),unstrat=(1+PLAN['secondary']*weight).tolist())


def tensors(stats,device):
    return {k:torch.tensor(v,device=device,dtype=torch.bool if k=='valid' else torch.float32)
            for k,v in stats.items() if k!='counts'}


def codes(y):
    # Exact three-way OR, including lateral co-occurrence, without a TF32 matmul.
    a,b,c,d,e,f=y[:,4:].split((3,6,3,3,3,3),1)
    pos=torch.stack([x.bool().any(1) for x in (a,b,c,d)],1)
    neg=torch.stack([x.bool().any(1) for x in (e,f)],1)
    return pos.long()+2*F.pad(neg.long(),(2,0))


def angular_loss(cos,ya,code,tables,arm):
    beta=tables['beta'];z=PLAN['scale']*cos
    def ce(offset):return F.binary_cross_entropy_with_logits(z+offset,ya,reduction='none')
    if arm=='unstrat':return (ce(beta[:,4])*tables['unstrat']).mean()
    b=((code&2)>0)&tables['valid'][:,2];s=((code&1)>0)&tables['valid'][:,3]
    core=ce(torch.where(code==0,beta[:,0],beta[:,1]))
    extra=(b*ce(beta[:,2])+s*ce(beta[:,3]))/(b.float()+s.float()).clamp_min(1.)
    return (core+PLAN['secondary']*extra).mean()


def angular(m,s):
    # Gates were detached in the parent, but the readout still depended on hr. Stop the full condition here.
    c=s['c'].detach();q=align.routing.norm(m.aq+m.cond(c));h,att=old.read(q,s['k'],s['v'],96)
    u=m.path[0](h)+m.path[1](c)+m.path[2](h*m.path[3](c).tanh())
    penultimate=F.gelu(align.routing.norm(u))
    return F.cosine_similarity(penultimate,m.aout,dim=-1),penultimate,att


@torch.no_grad()
def permute(x,y,groups):
    # Sort each class-label bucket by prefix and rotate halfway: maximum feasible different-prefix matches.
    n=len(x)//2;check(len(x)==2*n and y.shape==x.shape and groups.shape==(len(x),),'Paired views')
    index=torch.arange(n,device=x.device)[:,None].expand(n,4).clone()
    for j in range(4):
        for bit in (0,1):
            i=torch.where(y[:n,j]==bit)[0];i=i[torch.argsort(groups[i],stable=True)]
            index[i,j]=i.roll(len(i)//2)
    donor=torch.cat((index,n+index[:,[0,1,3,2]]))
    check(torch.equal(y.gather(0,donor),y),'Wrong target in sham')
    return x.gather(0,donor)


@torch.no_grad()
def vertices(q,w,y):
    paired=q.roll(len(q)//2,0)[:,old.dual.FLIP]
    u,v=q[:,4:],paired[:,4:]
    def mix(a,b):return torch.logaddexp(F.logsigmoid(a)-0.2876820724517809,F.logsigmoid(b)-1.3862943611198906)
    p=F.softplus(mix(u,v)-mix(-u,-v));positive=p@w.relu().T;negative=-(p@(-w).relu().T)
    return positive,negative,torch.where(y>0,negative,positive)


def robust_logits(a,dep,pos,neg,role,y,groups,arm):
    if arm=='write' or arm in DIR:return dep
    if arm=='net':return a+torch.where((dep-a).detach()*(2*y-1)<0,(dep-a).detach(),0.)
    check(arm=='role','Unknown arm')
    return a+role


def objective(p,h,raw,y,groups,arm,active,probe):
    if not active or arm=='original':
        loss,info,counts=old.objective(p,h,raw,y,groups,'paired',active,probe and active)
        if probe and not active:info=dict(active=False)
        return loss,info,counts
    f=h['field'];m=h['detail'];s=align.routing.extract(p.mod,h,raw,False);field=s['field']
    local,aux,z,both=align.read(p.mod,h,s,s['live'],'write');dep=align.writeback(local,both)
    aux.update(hr=s['hr'],ar=s['ar']);ya=y[:,:4];a=z[:,:4]
    w=f.signs*F.softplus(f.factor.detach());pos,neg,role=vertices(local['z'],w,ya)
    action=robust_logits(a,dep[:,:4],pos,neg,role,ya,groups,arm)
    final_z=dep if arm=='write' or arm in DIR else torch.cat((action,dep[:,4:]),1)
    task=old.dual.task(p.mod,field,y,f.prior)+old.dual.task(p.mod,local,y,f.prior,field['z'].detach())
    def bce(t):return F.binary_cross_entropy_with_logits(t,y,reduction='none')
    final=4*old.dual.balanced(bce(final_z))+.2*old.dual.ranking(dep,y,groups)
    terms,counts=old.pair_terms(y,groups,field,local,z,aux,'paired')
    loss=task+.5*final+sum(w*v for w,v in zip(old.PLAN['weight'][1:],terms))
    info={}
    if arm in DIR:
        cos,pen,att=angular(m,s);code=codes(y)
        labels=permute(code,ya,groups) if arm=='permuted' else code
        extra=PLAN['strength']*angular_loss(cos,ya,labels,p.risk,arm)
        if probe:
            check(torch.equal(att,aux['aa']),'Angular path address mismatch')
            targets=[m.aout,pen,m.cond[2].weight,m.kv.weight,m.aq]
            block=[s['hr'],s['c'],s['r'],m.rq.weight,m.rout,f.factor,field['z']]
            g=torch.autograd.grad(extra,targets+block,retain_graph=True,allow_unused=True)
            check(all(v is None for v in g[len(targets):]) and all(v.norm()>0 for v in g[:len(targets)]),'Auxiliary path leak')
            v=torch.autograd.grad(loss,m.cond[2].weight,retain_graph=True)[0]
            radial=max(float(F.cosine_similarity(a.detach(),b,dim=-1,eps=1.e-14).abs().max()) for a,b in zip(targets[:2],g[:2]))
            info.update(radial=radial,dir_loss=float(extra.detach()),changed=int((code!=labels).sum()),
                        path_ratio=float(g[2].norm()/v.norm().clamp_min(1.e-12)),leak=False,
                        cos_to_task=float(F.cosine_similarity(g[2].flatten(),v.flatten(),dim=0)))
        loss=loss+extra
    if probe:
        info.update(align.inspect(h,local,aux,dep,both))
        torch.testing.assert_close(a+pos+neg,dep[:,:4],rtol=2.e-6,atol=2.e-6)
        if arm=='role':
            best=torch.stack([(2*ya-1)*v for v in (a,a+pos,a+neg,dep[:,:4])]).amin(0)
            torch.testing.assert_close((2*ya-1)*action,best,atol=2.e-6,rtol=2.e-6)
        def grad(v):return torch.autograd.grad(v,m.cond[2].weight,retain_graph=True)[0]
        base=grad(loss);d=grad(2*old.dual.balanced(bce(final_z)-bce(z)))
        g=torch.autograd.grad(action.sum(),local['z'],retain_graph=True)[0]
        check(g[:,:4].norm()>0 and not g[:,4:].any() and torch.isfinite(d).all(),'Terminal leakage')
        report=codes(y)>0
        def pressure(t):
            u=(t.detach().sigmoid()-ya).abs()
            return [float(u[:,2:][q[:,2:]].sum()) for q in (report,~report)]
        info.update(side_raw=pressure(a),side_write=pressure(dep[:,:4]),relative_change=float(d.norm()/base.norm().clamp_min(1.e-12)),
                    active=int(((action-a).abs()>1.e-6).sum()),logit_delta=float((action-a).abs().mean().detach()),
                    pressure=float((action.detach().sigmoid()-ya).abs().sum()),terminal_leak=int(g[:,4:].count_nonzero()))
    return loss,info,counts
