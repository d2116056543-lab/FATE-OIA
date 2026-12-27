"""Learn the utility of moving a predicate query, without a second inference head."""
import torch
from torch.nn import functional as F
from ci29_parent import check
import ci33_witness as old
import ci33_increment as routing


ARMS=('original','stat','sham','uncentered','side','daw')
PLAN=dict(parent=old.PLAN,arms=list(ARMS),primary='daw',start=390,static_weight=.15,gain_weight=.25,
          temperature=2.,static='aq + stop(cond(0))',anchor='signed deployed action, single-column intervention',
          center='project out per-action weighted mean of gain, equal class mass; skip absent classes',
          sham='only the auxiliary query uses wrong owner; all direct paths are factual',
          selection='epoch four only, no test, no feature cache, independent heads, frozen readout',
          gate=dict(outer=6,cal=3,outer_p=.05,each_min=-3,controls=['stat','sham'],common_min=0,
                    abs_rate=.0015,reason_min=-2,reason_loss=.0015,side_win=.55,mean_share=.25,
                    positive=[.2,.8],require_lateral_gain=True))


def balanced_weights(y,weight):
    pos=y*weight;neg=(1-y)*weight;a=pos.sum(0);b=neg.sum(0)
    valid=(a>0)&(b>0)
    w=.5*(pos/a.clamp_min(1.e-12)+neg/b.clamp_min(1.e-12))
    return w*valid,valid


def average(x,valid):
    return (x*valid).sum()/valid.sum().clamp_min(1)


def gains(change,static,y,cut,arm):
    difficulty=(y-(static.detach()-cut).sigmoid()).abs().clamp_min(1.e-6)
    w,ok=balanced_weights(y,difficulty)
    if arm=='side':ok=ok & (torch.arange(4,device=y.device)>=2)
    # Remove the intercept rather than trying to identify it with a second free intercept.
    if arm!='uncentered':change=change-(change*w).sum(0,keepdim=True)
    loss=F.softplus(-PLAN['temperature']*(2*y-1)*change)
    return average((w*loss).sum(0),ok),ok


def route(m,s,q):
    h,att=old.read(q,s['k'].detach(),s['v'].detach(),96)
    c=s['c'].detach()
    def proj(i,x):return F.linear(x,m.path[i].weight.detach())
    u=proj(0,h)+proj(1,c)+proj(2,h*proj(3,c).tanh())
    return (F.gelu(routing.norm(u))*m.aout.detach()).sum(-1),att


def queries(m,s,sham):
    hr=s['hr'].detach();r=s['r'].detach()
    mask=F.one_hot(old.mapping('wrong' if sham else 'paired',r.device),4).float().T
    roles=torch.cat((m.role[0](hr[:,:15]),m.role[1](hr[:,15:])),1)
    c=mask@(roles*r.sigmoid().unsqueeze(-1))
    static=routing.norm(m.aq+m.cond(torch.zeros_like(c)).detach())
    live=routing.norm(m.aq.detach()+m.cond(c))
    return static,live


def terms(m,s,deployed,y,cut,arm):
    stat,addr=queries(m,s,arm=='sham');ds,_=route(m,s,stat);da,att=route(m,s,addr)
    with torch.no_grad():factual,_=route(m,s,s['live'].detach())
    # Other three energy coordinates and the simultaneous terminal message are unchanged.
    static=deployed.detach()+old.action_mix(ds-factual)
    change=old.action_mix(da-ds.detach())
    w,valid=balanced_weights(y,torch.ones_like(y))
    ls=average((w*F.binary_cross_entropy_with_logits(static,y,reduction='none')).sum(0),valid)
    lg,ok=gains(change,static,y,cut,arm)
    return ls,lg,dict(static=static,change=change,ok=ok,att=att,query=addr)


def grad_check(h,loss,allowed):
    params=dict(h.named_parameters());g=torch.autograd.grad(loss,tuple(params.values()),retain_graph=True,allow_unused=True)
    norms={k:float(v.norm()) for k,v in zip(params,g) if v is not None}
    check(set(norms)=={k for k in params if k.startswith(allowed)} and all(0<x<float('inf') for x in norms.values()),'Auxiliary gradient leak or dead path')
    return norms


def objective(p,h,raw,y,groups,arm,active,probe):
    main,info,counts=old.objective(p,h,raw,y,groups,'paired',active,probe and active)
    if not active or arm=='original':return main,(info if active or not probe else dict(active=False)),counts
    m=h['detail']
    with torch.no_grad():
        s=routing.extract(p.mod,h,raw,False)
        _,aux,_,both=routing.read(p.mod,h,s,s['live']);deployed=both[:,:4]
    ls,lg,v=terms(m,s,deployed,y[:,:4],p.daw_cut,arm)
    extra=PLAN['static_weight']*ls
    if arm!='stat':extra=extra+PLAN['gain_weight']*lg
    if probe:
        gs=grad_check(h,ls,'detail.aq');gg=grad_check(h,lg,('detail.cond.','detail.role.'))
        if arm!='sham':
            check(torch.equal(v['att'],aux['aa']) and torch.equal(v['query'],s['live']),'Auxiliary address differs')
            torch.testing.assert_close(v['static']+v['change'],deployed,rtol=0,atol=2.e-6)
        check((v['att'].gt(0).sum(-1)==96).all(),'Budget drift')
        def grad(loss):return torch.autograd.grad(loss,m.cond[2].weight,retain_graph=True)[0].flatten()
        g0=grad(main);g1=grad(lg)*PLAN['gain_weight']
        info.update(stat=gs,gain=gg,applied=arm!='stat',valid=int(v['ok'].sum()),
                    stat_loss=float(ls.detach()),gain_loss=float(lg.detach()),mean_abs=float(v['change'].abs().mean().detach()),
                    ratio=float(g1.norm()/g0.norm().clamp_min(1.e-12)),cos=float(F.cosine_similarity(g0,g1,dim=0)))
    return main+extra,info,counts
