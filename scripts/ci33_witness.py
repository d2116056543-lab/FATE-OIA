"""Direct fine-grid predicate witnesses and conditional action discrimination."""
import copy
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import ci33_dual as dual
import ci30_predicate as decoder
from ci29_parent import check

ARMS=('fine','plain','wrong','paired')
PLAN=dict(width=128,reason_topk=48,action_topk=96,bridge=.15,weight=[.5,.25,.15,.2,.05],
          smooth_cap=3.,reason_margin=.50,action_margin=.35,hamming=2.,warmup=1,
          lr=.00075,wd=.03,batch=30,epochs=4,mirror=.25,average=False)
OWNER=[0]*3+[1]*6+[2]*3+[3]*3+[2]*3+[3]*3
# Fixed derangement: equal counts per owner, with left/right and longitudinal roles broken.
SHAM=[1]*3+[0]*3+[2]*3+[3]*3+[1]*3+[3]*3+[2]*3
assert sorted(OWNER)==sorted(SHAM) and all(i!=j for i,j in zip(OWNER,SHAM))


def mapping(arm,device):
    return torch.tensor(SHAM if arm=='wrong' else OWNER,device=device)


def read(q,key,value,budget):
    s=q@key.transpose(1,2)/math.sqrt(key.shape[-1])
    score,ix=s.topk(budget,dim=-1)
    a=torch.zeros_like(s).scatter(2,ix,score.softmax(-1))
    return a@value,a


class Witness(nn.Module):
    def __init__(self):
        super().__init__()
        d=PLAN['width']
        self.kv=nn.Linear(1152,2*d,bias=False)
        self.pos=nn.Linear(6,d,bias=False)
        self.rq=nn.Linear(25,21*d)
        self.aq=nn.Parameter(torch.randn(4,d))
        self.rout=nn.Parameter(torch.randn(21,d)*.022)
        self.aout=nn.Parameter(torch.randn(4,d)*.022)
        self.role=nn.ModuleList([nn.Linear(d,d,bias=False) for _ in range(2)])
        self.cond=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Linear(d,d,bias=False))
        self.path=nn.ModuleList([nn.Linear(d,d,bias=False) for _ in range(4)])

    def forward(self,mod,raw,field,f,arm,mode):
        z=dual.bridge(field['z'],PLAN['bridge']); en=dual.bridge(field['energy'],PLAN['bridge'])
        # Cell-major order is shared with f.geo, not raster order on the 45x80 image.
        k,v=self.kv(raw.flatten(1,2)).chunk(2,-1); d=k.size(-1)
        k=F.layer_norm(k+self.pos(f.geo),(d,));v=F.layer_norm(v,(d,))
        if mode=='pooled':v=v.unflatten(1,(144,25)).mean(2,keepdim=True).expand(-1,-1,25,-1).flatten(1,2)
        qr=F.layer_norm(self.rq(z.tanh()).reshape(len(z),21,d),(d,))
        hr,ar=read(qr,k,v,PLAN['reason_topk'])
        r=z[:,4:]+(hr*self.rout).sum(-1)
        owner=mapping('wrong' if mode=='misroute' else arm,z.device)
        mask=F.one_hot(owner,4).float().T
        role=torch.cat((self.role[0](hr[:,:15]),self.role[1](hr[:,15:])),1)
        c=mask@(role*r.detach().sigmoid().unsqueeze(-1))
        if mode=='no_cond':c=torch.zeros_like(c)
        qa=F.layer_norm(self.aq+self.cond(c),(d,))
        h,aa=read(qa,k,v-v.mean(1,keepdim=True),PLAN['action_topk'])
        if mode=='no_visual':h=torch.zeros_like(h)
        direct=self.path[0](h); interaction=self.path[2](h*self.path[3](c).tanh())
        def delta(u):return (F.gelu(F.layer_norm(u,(d,)))*self.aout).sum(-1)
        da=delta(direct+self.path[1](c)+interaction)
        energy=en+da@f.states.T
        local=dict(z=torch.cat((mod.addon.marginal(energy,f.states),r),1),energy=energy)
        return local,dict(c=c,h=h,disc=delta(direct),hr=hr,ar=ar,aa=aa)


def fresh(p):
    field=dual.fresh(p,['dual'])['dual']['field']
    head=nn.ModuleDict({'field':field,'detail':Witness().cuda()})
    return nn.ModuleDict({arm:copy.deepcopy(head) for arm in ARMS})


def action_mix(z):return .75*z+.25*z.roll(len(z)//2,0)[:,[0,1,3,2]]


def predict(mod,h,raw,arm,mode='live'):
    f=h['field'];field=f(raw)
    local,aux=h['detail'](mod,raw,field,f,arm,mode)
    q=local['z'];both=dual.joint(h,q,None)
    z=torch.cat((action_mix(q[:,:4]),both[:,4:]),1)
    return field,local,aux,z,both


def compare(s,weight,margin):
    diff=s[:,None]-s[None,:];v=F.softplus(margin-diff)
    # Bounded influence without a zero gradient on every severely reversed pair.
    v=v/(1.+v/PLAN['smooth_cap'])
    return ((weight*v).sum((0,1))/weight.sum((0,1)).clamp_min(1.e-6)).mean()


def pair_terms(y,groups,field,local,z,aux,arm):
    owner=mapping(arm,y.device); pos=y[:,None]>0; neg=y[None,:]==0
    pairs=(pos&neg&(groups[:,None]!=groups[None,:])[:,:,None]).float()
    a,r=y[:,:4],y[:,4:];d=(r[:,None]-r[None,:]).abs()@F.one_hot(owner,4).float()
    same=a[:,None,owner]==a[None,:,owner]
    u=field['z'][:,:4].detach(); dist=(u[:,None]-u[None,:]).abs()
    wa=pairs[:,:,:4]*(-dist).exp(); wr=pairs[:,:,4:]
    if arm in ('paired','wrong'):
        wa=wa*(-PLAN['hamming']*d).exp();wr=wr*same
    sep=F.cosine_similarity(aux['h'],aux['c'].detach(),dim=-1).square().mean()
    terms=[compare(z[:,:4],wa,.35),compare(action_mix(aux['disc']),wa,.35),
           compare(local['z'][:,4:],wr,.5),sep]
    counts=torch.cat(((pairs[:,:,:4]*(d==0)).sum((0,1)),(pairs[:,:,4:]*same).sum((0,1))))
    return terms,counts


def objective(p,h,raw,y,groups,arm,active,probe):
    prior=h['field'].prior
    if not active:return dual.task(p.mod,h['field'](raw),y,prior),{},None
    field,local,aux,z,both=predict(p.mod,h,raw,arm)
    loss=dual.task(p.mod,field,y,prior)+dual.task(p.mod,local,y,prior,field['z'].detach())
    final=4.*dual.balanced(F.binary_cross_entropy_with_logits(z,y,reduction='none'))+.2*dual.ranking(z,y,groups)
    terms,counts=pair_terms(y,groups,field,local,z,aux,arm)
    loss=loss+PLAN['weight'][0]*final
    if arm!='fine':loss=loss+sum(w*t for w,t in zip(PLAN['weight'][1:],terms))
    diag={}
    if probe:
        def grad(t,par):return float(torch.autograd.grad(t,par,retain_graph=True)[0].norm())
        for k,budget in [('aa',96),('ar',48)]:
            a=aux[k].detach();check((a.gt(0).sum(-1)==budget).all() and (a.sum(-1)-1).abs().max()<2.e-6,'Budget')
        f=h['field'];m=h['detail'];a,b=local['z'].detach().chunk(2)
        ref=decoder.signed_readout(a.cpu().numpy(),b.cpu().numpy(),(f.signs*F.softplus(f.factor)).detach().cpu().numpy(),prior.cpu().numpy(),mode='no_a')
        err=float(np.abs(z[:len(a)].detach().cpu().numpy()-ref).max());check(err<1.e-5,'Deployed output')
        diag=dict(action_from_witness=grad(z[:,:4].sum(),aux['hr']),action_query=grad(z[:,:4].sum(),m.aq),
                  witness_query=grad(z[:,4:].sum(),m.rq.weight),bridge=grad(z[:,:4].sum(),field['energy']),
                  interaction=grad(z[:,:4].sum(),m.path[2].weight))
        if arm!='fine':diag.update(contrast_a=grad(terms[1],m.aq),contrast_r=grad(terms[2],m.rout))
        check(all(0.<v<math.inf for v in diag.values()),'Disconnected gradient')
        diag.update(max_error=err,pairs=counts.tolist())
    return loss,diag,counts.detach()
