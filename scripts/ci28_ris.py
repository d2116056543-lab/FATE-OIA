"""Competitive redundancy routing at matched mass and residual boundary ranking."""
import copy
import math

import torch
from torch import nn
from torch.nn import functional as F


graph=None  # Bound to the exact graph module used in the calibration precondition.
ARMS=('fixed','rank','graph','joint','shuffle','scramble','raw')
RANK=('rank','joint','shuffle','raw')
DESIGN=dict(arms=list(ARMS),graph_enabled=True,steps=3,damping=.5,initial=[-1.,1.,0.],budget=16,
            sigma=1.5,floor=.1,margins=[.25,.15],ema=.98,coeff=[.06,.04,.1],local_start=2,
            matched=['graph','joint','shuffle','scramble'],unmatched=['raw'],rank=list(RANK),
            scope='Frozen trunk; matched global training. Joint CE + reason BCE preserved; local objectives only.')


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def build(fixed):
    arms=nn.ModuleDict({'fixed':fixed})
    for name in ARMS[1:]:
        h=copy.deepcopy(fixed)
        if name!='rank':
            for tr,n in ((h.a,4),(h.r,21)):
                r=h.prior.new_tensor([-1.,math.log(math.expm1(.75)),0.])
                tr.competition=nn.Parameter(r[:,None,None].expand(3,n,1).clone())
        if name in RANK:
            h.register_buffer('error_rate',h.prior.new_full((4,),.25))
        arms[name]=h
    return arms


def permute(r,seed):
    gen=torch.Generator(device=r.device).manual_seed(seed)
    p=torch.rand(r.shape[:2],device=r.device,generator=gen).argsort(1)
    return r.gather(1,p[:,:,None].expand_as(r)).gather(2,p[:,None,:].expand_as(r))


def top(s):
    return torch.zeros_like(s).scatter_(2,s.topk(16,-1).indices,1.)*s.sigmoid()


def compete(score,r,params,restore=True):
    alpha,rho,psi=params.unbind(0)
    strength,temp,discount=4.*alpha.sigmoid(),F.softplus(rho)+.25,psi.sigmoid()
    z=score
    for _ in range(3):
        z=.5*z+.5*(score-strength*((z/temp).softmax(-1)@r))
    g=top(z/temp)
    g=g/(1.+discount*(g@r))
    orig=top(score)
    if restore:
        # Preserve total evidence before sign splitting, not after log aggregation.
        g=g*(orig.sum(-1,keepdim=True)/g.sum(-1,keepdim=True).clamp_min(1.e-8))
    return g,orig


def query(head,raw,x):
    scores,values=[],[]
    for tr in (head.a,head.r):
        h=tr.features(raw,head.geo)
        q=tr.query(x['z'].detach().tanh()).reshape(len(raw),-1,48)
        s=q@tr.key(h).transpose(1,2)/math.sqrt(48.)
        scores.append(F.layer_norm(s,(144,)))
        values.append(tr.value(h).transpose(1,2))
    return torch.cat(scores,1),torch.cat(values,1)


def select(head,s,r,key):
    if key in ('fixed','rank','plain'):
        g=top(s)
        return g,g
    coeff=torch.cat((head.a.competition,head.r.competition),1)
    return compete(s,r,coeff,key!='raw')


def boundary(x,ref,pairs,prior,margin):
    a=ref.detach()
    gap=a[:,None]-a[None,:]
    mid=.5*(a[:,None]+a[None,:])-prior
    w=pairs*((-(gap.square()+mid.square())/4.5).exp()+.1)
    return (w*F.softplus(margin-(x[:,None]-x[None,:]))).sum((0,1))/w.sum((0,1)).clamp_min(1.e-6)


def rank_loss(head,base,pred,unary,y):
    pos=y[:,None]>0
    pairs=(pos & (y[None,:]==0)).float()
    p=pairs[:,:,:4]
    z=pred[:,:4]
    with torch.no_grad():
        denom=p.sum((0,1))
        err=(p*(z[:,None]<=z[None,:])).sum((0,1))/denom.clamp_min(1.)
        ema=head.error_rate
        ema.copy_(torch.where(denom>0,.98*ema+.02*err,ema))
        w=(ema/ema.mean().clamp_min(1.e-6)).clamp(.5,2.)*(denom>0)
        w=w/w.sum().clamp_min(1.e-6)
    prior=head.prior[:4].logit()
    joint=boundary(z,z,p,prior,.25)
    residual=boundary(unary,base[:,:4],p,prior,.15)
    # Same full tensor arithmetic as the archived reason rank term; do not change that branch.
    gap=base[:,None]-base[None,:]
    weight=pairs*(-2*gap.abs()).exp()*(1.+(gap<=0).float())
    delta=pred[:,None]-pred[None,:]
    orig=(weight*F.softplus(-delta)).sum((0,1))/weight.sum((0,1)).clamp_min(1.e-6)
    return (.06*joint+.04*residual)@w+.1*orig[4:].mean(),w


def loss(mods,key,head,raw,x,y,groups,t):
    d,ex=mods[:2]
    s,v=query(head,raw,x)
    r=x['ris_graph']
    if key in ('shuffle','scramble'):
        r=permute(r,282113+50000+t)
    g,orig=select(head,s,r,key)
    pred=head.predict(d,x,g,v,'fixed')
    unary=head.a.aggregate(g[:,:4],v[:,:4],'fixed')
    if key in RANK:
        rank,w=rank_loss(head,x['z'],pred['z'],unary,y)
    else:
        rank=.2*ex.ranking(pred['z'],y,focus=x['z'])
        w=raw.new_full((4,),.25)
    task=d.losses(pred,y,head.prior)[0].mean()+rank
    if t==390:
        grads=torch.autograd.grad(task,[head.a.key.weight,head.r.key.weight],retain_graph=True)
        require(all(q.norm()>0 for q in grads),'Selection pathway untrained')
        if key!='rank':
            cs=torch.autograd.grad(task,[head.a.competition,head.r.competition],retain_graph=True)
            require(all((q.abs().sum((1,2))>0).all() for q in cs),'Dead graph coefficients')
        require(((g>0).sum(-1)==16).all(),'Wrong activation budget')
    stats=torch.stack([rank.detach(),g[:,:4].sum(-1).mean(),g[:,3].sum(-1).mean(),
                      ((g>0)&(orig==0)).float().sum(-1).mean(),unary.abs().mean()])
    return task,torch.cat((stats,w))


@torch.no_grad()
def views(mods,arms,raw,x,groups,seed):
    d,_,_,_,b,_=mods
    r=graph(raw)
    wrong=permute(r,seed)
    out={}
    for key in ARMS[1:]:
        head=arms[key]
        s,v=query(head,raw,x)
        g,orig=select(head,s,wrong if key in ('shuffle','scramble') else r,key)
        require(((g>0).sum(-1)==16).all(),'Missing cells')
        if key!='raw':
            require(torch.allclose(g.sum(-1),orig.sum(-1),atol=2.e-5,rtol=1.e-5),'Mass drift')
        def read(a):
            return head.predict(d,x,a,v,'fixed')['z']
        out[key]=read(g)
        out[key+'_u']=head.a.aggregate(g[:,:4],v[:,:4],'fixed')
        out[key+'_mass']=g.sum(-1)
        out[key+'_plain_mass']=orig.sum(-1)
        out[key+'_new']=((g>0)&(orig==0)).sum(-1).byte()
        if key in ('joint','graph','raw'):
            out[key+'_plain']=read(orig)
            out[key+'_misgraph']=read(select(head,s,wrong,key)[0])
            out[key+'_misplaced']=read(b.permute(g,seed))
            out[key+'_rho']=1.-(g/(1.+g@r)).sum(-1)/g.sum(-1)
            out[key+'_rho0']=1.-(orig/(1.+orig@r)).sum(-1)/orig.sum(-1)
    return out
