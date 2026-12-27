"""Separate signed deployment alignment from training-only predicate supervision."""
import numpy as np
import torch
from torch.nn import functional as F
from ci29_parent import check
import ci33_witness as old
import ci33_dual as dual
import ci30_predicate as decoder
import ci33_increment as routing

ARMS=('original','write','split','strata','sham','shared')
PLAN=dict(old.PLAN,primary='shared',arms=list(ARMS),quotas=[.45,.35,.20],margin=.35,
          pair_seed=820881,extra_parameters=512,cf_mix=[.9,.1],loss_budget=[.25,.20,.20],
          donor='label-only one-to-one; same view, distinct prefixes; mirror uses same source indices',
          minimum_tp=8,minimum_action=.7565,minimum_reason=.5045,minimum_unprojected=.492,
          minimum_reason_tp=-5,minimum_replaced=20)


def attach(head):
    m=head['detail'];g=torch.Generator().manual_seed(PLAN['pair_seed'])
    m.aout_c=torch.nn.Parameter((torch.randn(4,128,generator=g)*.022).to(m.aout))


def visual(m,s,c,query):
    h,aa=old.read(query,s['k'],s['v'],96)
    direct=m.path[0](h);inter=m.path[2](h*m.path[3](c).tanh())
    def delta(x):return (F.gelu(routing.norm(x))*m.aout).sum(-1)
    return delta(direct+inter),dict(c=c,h=h,aa=aa,disc=delta(direct),hr=s['hr'],ar=s['ar'])


def read(mod,head,s,query,arm,mode='live'):
    if arm in ('original','write'):return routing.read(mod,head,s,query)
    m=head['detail'];f=head['field'];c=s['c']
    vis,aux=visual(m,s,c,query);sem=(F.gelu(routing.norm(m.path[1](c)))*m.aout_c).sum(-1)
    if mode=='drop_visual':vis=torch.zeros_like(vis)
    if mode=='drop_condition':sem=torch.zeros_like(sem)
    energy=s['energy']+(vis+sem)@f.states.T
    local=dict(z=torch.cat((mod.addon.marginal(energy,f.states),s['r']),1),energy=energy)
    both=dual.joint(head,local['z'],None);aux.update(vis=vis,semantic=sem)
    return local,aux,torch.cat((old.action_mix(local['z'][:,:4]),both[:,4:]),1),both


def label_masks(y):
    reason=y[:,4:];owner=F.one_hot(old.mapping('paired',y.device),4).float()
    silent=reason@owner==0
    limit=reason[:,15:]@owner[15:]>0
    front=torch.arange(4,device=y.device)<2
    pos=(y[:,:4]>0)&(~silent|~front)
    neg=(y[:,:4]==0)&torch.where(front,silent,limit)
    return silent,limit,pos,neg,front


@torch.no_grad()
def match(y,groups,t):
    # Pair identities are independent of model predictions and shared by all arms.
    n=len(y)//2;dev=y.device;g=groups[:n];ix=torch.arange(n,device=dev)[:,None].expand(n,4)
    silent,limit,pos,neg,front=label_masks(y[:n]);gen=torch.Generator(device=dev).manual_seed(PLAN['pair_seed']+t)
    def order(mask):return (torch.rand((n,4),generator=gen,device=dev)+2*(~mask).float()).argsort(0)
    i,j=order(pos),order(neg)
    valid=pos.gather(0,i)&neg.gather(0,j)&(g[i]!=g[j]);anchor=torch.where(front,i,j)
    ok=(g[:,None,None]!=g[i])&(g[:,None,None]!=g[j])
    # The third image has no report for this action, unlike the matched donor.
    ok=ok&silent[:,None,:];valid=valid&ok.any(0)
    third=torch.rand((n,n,4),generator=gen,device=dev).masked_fill(~ok,-1.).argmax(0)
    def scatter(a,b):
        idx=ix.clone()
        for p in (i,j):
            idx=idx.scatter(0,p,torch.where(valid,a if p is i else b,idx.gather(0,p)))
        return idx
    def expand(v):return torch.cat((v,v[:,routing.PI]+n))
    return (expand(i),expand(j),torch.cat((valid,valid[:,routing.PI])),expand(scatter(anchor,anchor)),
            expand(scatter(third,third)))


def bounded(margin):
    v=F.softplus(.35-margin);return v/(1.+v/3.)


def stratified(y,g,u,z,tau,prior,vis):
    silent,limit,pos,neg,front=label_masks(y);n=len(y)//2
    half=torch.arange(len(y),device=y.device)//n
    valid=(g[:,None]!=g[None,:])&(half[:,None]==half[None,:])
    pairs=valid[:,:,None]&(y[:,None,:4]>0)&(y[None,:,:4]==0)
    longitudinal=pairs&front&pos[:,None]&neg[None,:]
    empty=pairs&~front&silent[:,None]&silent[None,:]
    cross=pairs&~front&silent[:,None]&limit[None,:]
    reported=pairs&~front&~silent[:,None]&limit[None,:]
    cut=torch.as_tensor(tau[:4],device=y.device,dtype=z.dtype).logit()
    distance=(z.detach()-cut).abs();d=u.detach()
    w=(-(d[:,None]-d[None,:]).abs()-.5*(distance[:,None]+distance[None,:])).exp()
    weight=torch.stack([longitudinal|empty,cross,reported]).float()*w
    denom=weight.sum((1,2));quota=z.new_tensor(PLAN['quotas'])[:,None]*(denom>1.e-6)
    def combine(scores,budget):
        v=bounded(scores[:,None]-scores[None,:]);avg=(weight*v).sum((1,2))/denom.clamp_min(1.e-6)
        per=(budget*avg).sum(0)/budget.sum(0).clamp_min(1.e-6)
        # Apply class weights AFTER normalizing each group, or they cancel.
        omega=(budget.sum(0)>0).float()/prior[:4]
        return (per*omega).sum()/omega.sum().clamp_min(1.e-6)
    local=quota.clone();local[1]=0;local[:,:2]=0
    return combine(z,quota),combine(vis,local),torch.stack([longitudinal|empty,cross,reported]).sum((1,2))


def counterfactual(m,s,aux,pair,arm):
    i,j,valid,anchor,third=pair
    if arm=='strata':v=aux['vis']
    else:
        index=anchor if arm=='shared' else third
        c=s['c'].gather(0,index[...,None].expand_as(s['c']))
        v,_=visual(m,s,c,routing.norm(m.aq+m.cond(c)))
    margin=v.gather(0,i)-v.gather(0,j)
    mass=valid.sum(0);per=(bounded(margin)*valid).sum(0)/mass.clamp_min(1)
    return per.sum()/(mass>0).sum().clamp_min(1),mass


def writeback(local,both):
    a=old.action_mix(local['z'][:,:4])
    # Value identical to the two-way decoder. Block only the terminal R -> A edge.
    return torch.cat((both[:,:4].detach()+(a-a.detach()),both[:,4:]),1)


def diagnostics(y,groups,field):
    r=y[:,4:];a=y[:,:4];owner=F.one_hot(old.mapping('paired',y.device),4).float()
    d=(r[:,None]-r[None,:]).abs()@owner
    empty=(r@owner)==0
    eligible=((a[:,None]>0)&(a[None,:]==0)&(groups[:,None]!=groups[None,:])[:,:,None])
    u=field['z'][:,:4].detach();w=eligible*(-(u[:,None]-u[None,:]).abs()-2*d).exp()
    pair_mass=w/w.sum((0,1),keepdim=True).clamp_min(1.e-6)
    silence=empty[:,None]&empty[None,:]
    return torch.stack([(eligible&(d==0)).sum((0,1)),(eligible&silence).sum((0,1)),
                        (pair_mass*silence).sum((0,1)),pair_mass.sum((0,1)),
                        (pair_mass*(d==0)).sum((0,1))]).detach()


def inspect(h,local,aux,z,both):
    f=h['field'];m=h['detail'];a,b=local['z'].detach().chunk(2)
    w=f.signs*F.softplus(f.factor)
    ref=decoder.signed_readout(a.cpu().numpy(),b.cpu().numpy(),w.detach().cpu().numpy(),f.prior.cpu().numpy())
    err=float(abs(ref-z[:len(a)].detach().cpu().numpy()).max())
    check(err<1.e-5 and torch.equal(z,both),'Mismatch to deployment')
    grad=torch.autograd.grad(z[:,:4].sum(),[local['z'],m.aq,aux['hr'],f.factor],retain_graph=True,allow_unused=True)
    upstream=torch.autograd.grad(old.action_mix(local['z'][:,:4]).sum(),f.factor,retain_graph=True)[0]
    check(not grad[0][:,4:].any() and torch.equal(grad[-1],upstream),'Terminal gradient leakage')
    check(grad[1].norm()>0 and grad[2].norm()>0,'No shared path')
    for k,budget in [('aa',96),('ar',48)]:
        check((aux[k].gt(0).sum(-1)==budget).all() and (aux[k].sum(-1)-1.).abs().max()<2.e-6,'Invalid budget')
    return dict(max_error=err,terminal_gradient=0.,action_query=float(grad[1].norm()),shared=float(grad[2].norm()))


def reference(p,h,raw,y,groups,probe):
    loss,info,_=old.objective(p,h,raw,y,groups,'paired',True,probe)
    with torch.no_grad():d=diagnostics(y,groups,h['field'](raw))
    return loss,info,d


def objective(p,h,raw,y,groups,arm,t,probe):
    if arm=='original':return reference(p,h,raw,y,groups,probe)
    f=h['field'];m=h['detail'];s=routing.extract(p.mod,h,raw,False);field=s['field']
    local,aux,z,both=read(p.mod,h,s,s['live'],arm);dep=writeback(local,both)
    aux.update(hr=s['hr'],ar=s['ar'])
    info=inspect(h,local,aux,dep,both) if probe else {}
    final_z=dep if arm=='write' else z
    task=dual.task(p.mod,field,y,f.prior)+dual.task(p.mod,local,y,f.prior,field['z'].detach())
    final=4*dual.balanced(F.binary_cross_entropy_with_logits(final_z,y,reduction='none'))+.2*dual.ranking(final_z,y,groups)
    terms,_=old.pair_terms(y,groups,field,local,z,aux,'paired')
    stats=diagnostics(y,groups,field);loss=task+.5*final
    if arm in ('write','split'):
        loss=loss+sum(w*v for w,v in zip(old.PLAN['weight'][1:],terms))
    else:
        strat,sides,mass=stratified(y,groups,field['z'][:,:4],z[:,:4],p.tau,f.prior,old.action_mix(aux['vis']))
        pair=match(y,groups,t);cf,active=counterfactual(m,s,aux,pair,arm)
        loss=loss+.25*strat+.20*(.9*cf+.1*sides)+.20*terms[2]
        stats=torch.cat((stats,mass.double(),active[None].double()))
        if probe:
            def gradients(value):
                targets=[m.cond[0].weight,m.cond[2].weight,m.path[2].weight]
                return torch.cat([v.flatten() for v in torch.autograd.grad(value,targets,retain_graph=True)])
            g=gradients(cf);other=gradients(counterfactual(m,s,aux,pair,'sham' if arm=='shared' else 'shared')[0])
            normal=gradients(task+.5*final)
            disconnected=torch.autograd.grad(cf,[s['r'],m.path[1].weight],allow_unused=True,retain_graph=True)
            check(all(v is None or not v.any() for v in disconnected),'Condition-only bypass')
            info.update(cf_norm=float(g.norm()),cf_ratio=float(g.norm()/normal.norm().clamp_min(1.e-8)),
                        donor_l2=float((g-other).norm()/g.norm().clamp_min(1.e-8)),
                        donor_cos=float(F.cosine_similarity(g,other,dim=0)),pairs=active.tolist())
    return loss,info,stats
