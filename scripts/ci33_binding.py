"""Matched training-side tests for stratified ranking and per-reason visual binding."""
import copy
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import ci33_witness as old
import ci33_dual as dual
import ci30_predicate as decoder
from ci29_parent import check

ARMS=('strata','unverified','add','sham','no_cost','bind')
PLAN=dict(architecture='single global field and local witness bank',epochs=4,warmup=1,lr=.00075,
          wd=.03,batch=30,mirror=.25,width=128,rank_width=64,prototypes=4,reason_topk=48,
          action_topk=96,bridge=.15,quiet=.15,alignment=.15,cost=.20,reason_rank=.2,
          stratified=[.25,.20,.25,.10],ema=.95,cap=3.,selection='fixed fourth epoch')


def ln(x):
    return F.layer_norm(x,(x.size(-1),))


class Binding(nn.Module):
    def __init__(self, reference, field):
        super().__init__()
        for k in ('kv','pos','rq','aq','rout','aout'):
            setattr(self,k,copy.deepcopy(getattr(reference,k)))
        self.vis=copy.deepcopy(reference.path[0])
        self.act=nn.Linear(128,64,bias=False);self.pred=nn.Linear(128,64,bias=False)
        self.bind=nn.Linear(64,1)
        self.proto=nn.Parameter(torch.randn(21,4,128)*.05)
        self.theta=nn.Parameter(torch.full((21,),.3))
        self.mu=nn.Parameter(torch.zeros(21))
        self.scale=nn.Parameter(field.factor.detach().clone().gather(0,field.signs.abs().argmax(0)[None]).flatten())
        self.register_buffer('sign',field.signs.sum(0).clone())
        self.register_buffer('confusion',torch.zeros(3,4))

    def align(self,hr,freeze=False):
        p=F.normalize(self.proto.detach() if freeze else self.proto,dim=-1)
        v=F.normalize(hr,dim=-1)
        return (v.unsqueeze(2)*p.unsqueeze(0)).sum(-1).amax(-1),p

    def vote(self,h,hr,owner,mode,arm,quiet=False):
        # Quietness is a training regularizer on the local vote only, never on image features.
        if quiet:h,hr=h.detach(),hr.detach()
        a=ln(self.act(h))[:,owner]; b=ln(self.pred(hr))
        product=(a+b)/math.sqrt(2.) if arm=='add' or mode=='add' else a*b
        gate=self.bind(product).squeeze(-1).sigmoid()
        local=(hr*(self.rout.detach() if quiet else self.rout)).sum(-1)
        if arm=='unverified':
            amplitude=F.softplus(local)
        else:
            sim,_=self.align(hr,quiet)
            amplitude=torch.sigmoid(4.*(sim-self.theta))*F.relu(F.softplus(local-self.mu)-math.log1p(math.exp(-1.5)))
        weight=self.sign*F.softplus(self.scale.detach() if quiet else self.scale)
        votes=amplitude*gate*weight
        da=votes@F.one_hot(owner,4).float()
        return da,votes,amplitude

    def forward(self,mod,raw,field,f,arm,mode):
        z=dual.bridge(field['z'],.15);energy=dual.bridge(field['energy'],.15)
        k,v=self.kv(raw.flatten(1,2)).chunk(2,-1);k=ln(k+self.pos(f.geo));v=ln(v)
        if mode=='pooled':v=v.unflatten(1,(144,25)).mean(2,keepdim=True).expand(-1,-1,25,-1).flatten(1,2)
        qr=ln(self.rq(z.tanh()).reshape(len(raw),21,128))
        hr,ar=old.read(qr,k,v,48);r=z[:,4:]+(hr*self.rout).sum(-1)
        qa=ln(self.aq).expand(len(z),-1,-1)
        h,aa=old.read(qa,k,v-v.mean(1,keepdim=True),96)
        visual=(F.gelu(ln(self.vis(h)))*self.aout).sum(-1)
        owner=old.mapping('wrong' if arm=='sham' or mode=='misroute' else 'paired',z.device)
        vote,edges,amp=self.vote(h,hr,owner,mode,arm)
        if mode=='mute':vote=torch.zeros_like(vote)
        e=energy+visual@f.states.T; full=e+vote@f.states.T
        local=dict(z=torch.cat((mod.addon.marginal(full,f.states),r),1),energy=full)
        return local,dict(h=h,hr=hr,aa=aa,ar=ar,owner=owner,visual=mod.addon.marginal(e,f.states),
                          vote=vote,edges=edges,amplitude=amp)


def build(ref,arms=ARMS):
    f=ref['field']; detail=Binding(ref['detail'],f).to(f.prior.device)
    model=nn.ModuleDict({'field':f,'detail':detail})
    return nn.ModuleDict({arm:copy.deepcopy(ref if arm=='strata' else model) for arm in arms})


def predict(mod,net,raw,arm,mode='live'):
    if arm=='strata':return old.predict(mod,net,raw,'paired',mode)[:4]
    field=net['field'](raw);local,aux=net['detail'](mod,raw,field,net['field'],arm,mode)
    both=dual.joint(net,local['z'],None)
    return field,local,aux,torch.cat((old.action_mix(local['z'][:,:4]),both[:,4:]),1)


def strata_weights(y,group,field,owner):
    valid=(group[:,None]!=group[None,:])[:,:,None]
    pairs=((y[:,None,:]>0)&(y[None,:,:]==0)&valid).float()
    a,r=y[:,:4],y[:,4:];mask=F.one_hot(owner,4).float()
    d=(r[:,None]-r[None,:]).abs()@mask
    u=field['z'][:,:4].detach();w=pairs[:,:,:4]*(-(u[:,None]-u[None,:]).abs()).exp()
    eq=w*(d==0);diff=w*(d!=0);wr=pairs[:,:,4:]*(a[:,None,owner]==a[None,:,owner])
    # Report empirical mass after within-batch normalization, not just exp(-2*d).
    base=w*(-2.*d).exp();s=base.sum((0,1));mass=(base*(d!=0)).sum((0,1))/s.clamp_min(1.e-6)
    counts=torch.cat(((pairs[:,:,:4]*(d==0)).sum((0,1)),(pairs[:,:,:4]*(d>0)).sum((0,1)),
                      wr.sum((0,1)),mass,(s>0).float()))
    return eq,diff,wr,(r@mask)==0,counts


def boundary(detail,z,y,tau):
    margin=z[:,:4]-tau[:4].logit();truth=y[:,:4]
    with torch.no_grad():
        pred=(margin>=0).float()
        batch=torch.stack(((pred*truth).mean(0),pred.mean(0),truth.mean(0)))
        detail.confusion.lerp_(batch,.05)
        tp,p,n=detail.confusion;f=(2.*tp/(p+n).clamp_min(1.e-6)).clamp(0.,1.)
        cost=f/(2.-f)
    phi=F.softplus(.25+(1.-2.*truth)*margin)
    return ((phi/(1.+phi/3.))*(truth+(1.-truth)*cost)).mean()


def objective(p,h,raw,y,g,arm,active,probe=False):
    f=h['field'];m=h['detail'];prior=f.prior
    if not active:return dual.task(p.mod,f(raw),y,prior),{},None
    field,local,aux,z=predict(p.mod,h,raw,arm)
    owner=old.mapping('paired',y.device) if arm=='strata' else aux['owner']
    eq,diff,wr,empty,counts=strata_weights(y,g,field,owner)
    action=z[:,:4];reason=old.compare(local['z'][:,4:],wr,.5)
    final=4.*dual.balanced(F.binary_cross_entropy_with_logits(z,y,reduction='none'))+.2*dual.ranking(z,y,g)
    loss=dual.task(p.mod,field,y,prior)+dual.task(p.mod,local,y,prior,field['z'].detach())+.5*final+.2*reason
    if arm=='strata':
        # Keep the old witness architecture and the total rank coefficients unchanged.
        def stratify(x):return .5*(old.compare(x,eq,.35)+old.compare(x,diff,.35))
        separation=F.cosine_similarity(aux['h'],aux['c'].detach(),dim=-1).square().mean()
        loss=loss+.25*stratify(action)+.15*stratify(old.action_mix(aux['disc']))+.05*separation
    else:
        a=old.action_mix(aux['visual']);hr=aux['hr']
        ranking=.25*old.compare(a,eq,.35)+.20*old.compare(a,diff,.35)+.25*old.compare(action,diff,.4)+.10*old.compare(action,eq,.35)
        loss=loss+ranking
        if arm!='no_cost':loss=loss+.20*boundary(m,z,y,torch.as_tensor(p.tau,dtype=z.dtype,device=z.device))
        if arm!='unverified':
            sim,proto=m.align(dual.bridge(hr,.2))
            penalty=(proto@proto.transpose(1,2)-torch.eye(4,device=y.device)).square().sum((1,2)).mean()
            align=F.binary_cross_entropy_with_logits(6.*(sim-m.theta),y[:,4:])+.05*penalty
            vote=m.vote(aux['h'],hr,owner,'live',arm,True)[0]
            quiet=((vote.square()*empty).sum(0)/empty.sum(0).clamp_min(1)).mean()
            loss=loss+.15*quiet+.15*align
    diag={}
    if probe:
        def grad(t,par):return float(torch.autograd.grad(t,par,retain_graph=True)[0].norm())
        native,flip=local['z'].detach().chunk(2)
        w=(f.signs*F.softplus(f.factor)).detach().cpu().numpy()
        ref=decoder.signed_readout(native.cpu().numpy(),flip.cpu().numpy(),w,prior.cpu().numpy(),mode='no_a')
        err=float(np.max(abs(ref-z[:len(ref)].detach().cpu().numpy())))
        check(err<1.e-5,'Paired decoder drift')
        for k,budget in [('aa',96),('ar',48)]:
            check((aux[k].gt(0).sum(-1)==budget).all() and (aux[k].sum(-1)-1).abs().max()<2.e-6,'Budget changed')
        diag.update(query=grad(action.sum(),m.aq),visual=grad(action.sum(),aux['h']),witness=grad(action.sum(),aux['hr']),
                    energy=grad(action.sum(),field['energy']),reason=grad(z[:,4:].sum(),m.rq.weight))
        if arm!='strata':
            diag.update(bind_act=grad(action.sum(),m.act.weight),bind_pred=grad(action.sum(),m.pred.weight))
            if arm!='unverified':
                diag.update(proto=grad(action.sum(),m.proto),gate=grad(action.sum(),m.mu))
                blocked=torch.autograd.grad(quiet,[m.aq,m.aout,m.rout,m.proto,m.kv.weight,m.scale],retain_graph=True,allow_unused=True)
                check(all(v is None for v in blocked),'Quiet term reached a protected tensor')
        check(all(0.<v<math.inf for v in diag.values()),'Disconnected component')
        diag.update(max_error=err,quiet_blocked=arm not in ('strata','unverified'))
    return loss,diag,counts.detach()
