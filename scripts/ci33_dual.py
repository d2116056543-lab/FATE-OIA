"""Matched RGB heads: deployment-aware predicate training and reflected address replay."""
import copy
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import ci29_parent as parent
from ci29_parent import check, SEED
import ci30_predicate as decoder
from ci30_views import FLIP, reflect, smooth

ARMS=('dual','signed','cross','roll','atom')
DESIGN=dict(warmup=1,bridge=.15,final=.5,xf=.25,margin=.03,contrast=.1,equiv=.05,distill=.10,
            rank=.2,lr=.00075,wd=.03,mirror=.25,threshold='fixed',roll=8,atom_width=64,beta=4.)


def shift(g):
    return g.reshape(-1,25,9,16).roll(8,-1).flatten(2)


def bridge(x,amount):
    return x.detach()+amount*(x-x.detach()) if amount else x.detach()


class Atom(nn.Module):
    def __init__(self):
        super().__init__()
        self.content=nn.Linear(768,64,bias=False)
        self.edge=nn.Linear(384,64,bias=False)
        self.norm=nn.LayerNorm(64)
        self.probe=nn.Linear(64,25,bias=False)
        self.gain=nn.Parameter(torch.zeros(25))

    def forward(self,raw):
        middle=raw[...,384:768].reshape(len(raw),144,5,5,384)
        edge=(middle-middle.mean(3,keepdim=True)).flatten(2,3)
        u=self.content(raw[...,384:])+self.edge(edge)
        score=self.probe(self.norm(u))
        t=DESIGN['beta']
        spread=(torch.logsumexp(t*score,2)-math.log(25))/t-score.mean(2)
        return (self.gain*spread).transpose(1,2)


class Reliability(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale=nn.Parameter(torch.zeros(21))
        self.bias=nn.Parameter(torch.zeros(21))

    def forward(self,match):
        # The centered multiplier is exactly one at initialization and cannot reverse signs.
        return 1.+.5*torch.tanh(self.bias+self.scale*match[:,4:])


def fresh(p,arms):
    from fate_oia.engine.ci26_base import seed_all
    m=p.mod
    y=torch.tensor([p.ds.samples[i].action+p.ds.samples[i].reason for i in p.fit],dtype=torch.float32)
    prior=(y.sum(0)+1)/(len(y)+2)
    counts=torch.bincount((y[:,:4]@(2.**torch.arange(4))).long(),minlength=16)+1
    seed_all(SEED)
    field=m.addon.build(m.exchange,None,prior,counts/counts.sum(),m.source.polarities())['route']['field']
    initial=m.reader.build(field,m.bass)
    check(torch.equal(prior,p.net['field'].prior.cpu()),'Fit prior drift')
    out=nn.ModuleDict()
    for k in arms:
        h=copy.deepcopy(initial)
        if k!='dual': h['reliability']=Reliability()
        if k=='atom': h['atom']=Atom()
        out[k]=h
    return out.cuda()


def track(h,geo,raw,z,dense):
    f=h.features(raw,geo)
    query=h.query(z.tanh()).reshape(len(z),-1,48)
    score=F.layer_norm(query@h.key(f).transpose(1,2)/math.sqrt(48.),(144,))
    if dense: g=score.softmax(-1)*16.
    else: g=score.sigmoid()*torch.zeros_like(score).scatter(2,score.topk(16,-1).indices,1.)
    return g,h.value(f).transpose(1,2)


def update(mod,h,x,g,v):
    da=h.a.aggregate(g[:,:4],v[:,:4],'dense')
    dr=h.r.aggregate(g[:,4:],v[:,4:],'fixed')
    energy=x['energy']+da@h.states.T
    return dict(energy=energy,z=torch.cat((mod.addon.marginal(energy,h.states),x['z'][:,4:]+dr),1))


def addresses(net,raw,x,enable_atom):
    h=net['local']
    a=track(h.a,h.geo,raw,x['z'],True);r=track(h.r,h.geo,raw,x['z'],False)
    g,v=(torch.cat(pair,1) for pair in zip(a,r))
    if enable_atom: v=v+net['atom'](raw)
    other=reflect(g.roll(len(g)//2,0))
    u=smooth(g); w=smooth(other)
    # Subtract the matched, equal-mass horizontal displacement before assigning reliability.
    def affinity(a,b): return ((a*b+1.e-12).sqrt()-1.e-6).sum(-1)
    match=affinity(u,w)-affinity(u,shift(w))
    return g,v,other,match


def joint(net,z,match,mode='live'):
    h=net['field']; paired=z.roll(len(z)//2,0)[:,FLIP]
    a=.75*z[:,:4]+.25*paired[:,:4]
    def mix(r,s):
        return torch.logaddexp(math.log(.75)+F.logsigmoid(r),math.log(.25)+F.logsigmoid(s))
    u,v=z[:,4:],paired[:,4:]; r=mix(u,v)-mix(-u,-v)
    rho=(net['reliability'](match) if 'reliability' in net and mode!='flat' else torch.ones_like(r))
    w=h.signs*F.softplus(h.factor)
    if mode=='opposite': w=w[:,decoder.SIDE.tolist()]
    pi=h.prior[:4]
    da=(rho*F.softplus(r))@w.T
    dr=(F.logsigmoid(a)-pi.log())@w.relu()+(F.logsigmoid(-a)-torch.log1p(-pi))@(-w).relu()
    return torch.cat((a if mode=='off' else a+da,r if mode=='off' else r+dr),1)


def forward(mod,net,raw,key,mode='live'):
    field=net['field'](raw);h=net['local']
    amt=DESIGN['bridge'] if key!='dual' else 0.
    x={k:bridge(field[k],amt) for k in ('z','energy')}
    g,v,other,match=addresses(net,raw,x,key=='atom' and mode!='no_atom')
    value=update(mod,h,x,g,v)
    z=joint(net,value['z'],match,mode)
    return field,x,g,v,other,match,value,z


def balanced(loss):
    return .5*(loss[:,:4].mean()+loss[:,4:].mean())


def task(mod,out,y,prior,focus=None):
    return mod.addon.losses(out,y,prior)[0].mean()+DESIGN['rank']*mod.exchange.ranking(out['z'],y,focus)


def ranking(z,y,groups):
    idx=(groups[:,None]!=groups[None,:])[:,:,None]
    pairs=idx&(y[:,None]>0)&(y[None,:]==0)
    diff=z[:,None]-z[None,:]
    w=(1.+(diff.detach()<=0).float())*torch.exp(-diff.detach().abs())*pairs
    loss=(F.softplus(-diff)*w).sum((0,1))/w.sum((0,1)).clamp_min(1.e-6)
    return .5*(loss[:4].mean()+loss[4:].mean())


def objective(mod,net,raw,y,groups,key,active,probe=False):
    h=net['local'];prior=h.prior
    if not active: return task(mod,net['field'](raw),y,prior),{}
    field,x,g,v,other,match,local,z=forward(mod,net,raw,key)
    info={};cfg=DESIGN
    loss=task(mod,field,y,prior)+task(mod,local,y,prior,x['z'].detach())
    if probe:
        with torch.no_grad():
            g0,v0=mod.reader.propose(h,raw,x['z'])
            off=mod.reader.update(mod.addon,h,x,g0,v0)['z']
            check(torch.equal(g,g0) and torch.equal(v,v0) and torch.equal(off,local['z']),'Initialization changed')
            check(torch.equal(reflect(reflect(g)),g) and torch.equal(shift(shift(g)),g),'Address involution')
            check((g[:,4:].gt(0).sum(2)==16).all() and (g[:,:4].sum(2)-16.).abs().max()<2.e-5,'Read budget')
            a,b=off.chunk(2);f=net['field']
            ref=decoder.signed_readout(a.cpu().numpy(),b.cpu().numpy(),(f.signs*F.softplus(f.factor)).cpu().numpy(),prior.cpu().numpy())
            info['deployment_max_error']=float(np.max(abs(z[:len(a)].cpu().numpy()-ref)))
            check(info['deployment_max_error']<1.e-5,'CI30 mismatch')
    if key=='dual':return loss,info
    bce=F.binary_cross_entropy_with_logits
    final=4.*balanced(bce(z,y,reduction='none'))+.2*ranking(z,y,groups)
    loc=local['z'].detach();glob=field['z']
    win=(bce(glob.detach(),y,reduction='none')-bce(loc,y,reduction='none')).clamp(0.,1.)
    loss=loss+cfg['final']*final+cfg['distill']*balanced(win*bce(glob,loc.sigmoid(),reduction='none'))
    if probe:
        def grad(t,par): return float(torch.autograd.grad(t,par,retain_graph=True)[0].norm())
        info.update(action_to_reason=grad(z[:,:4].sum(),h.r.value[-1].weight),
                    reason_to_action=grad(z[:,4:].sum(),h.a.value[-1].weight),
                    query_bridge=grad((g*g).sum(),field['z']),energy_bridge=grad(local['energy'].sum(),field['energy']),
                    gate=grad(final,net['reliability'].scale))
        check(all(0.<v<math.inf for k,v in info.items() if k!='deployment_max_error'),'Disconnected path')
    if key=='signed':return loss,info
    real=other if key!='roll' else shift(other)
    cross=update(mod,h,x,real.detach(),v)
    with torch.no_grad():
        wrong=update(mod,h,x,shift(real),v)['z']
        counter=bce(wrong,y,reduction='none')
    delta=bce(cross['z'],y,reduction='none')-counter
    # Detached wrong branch: cannot win the contrast by degrading its prediction.
    margin=balanced(F.relu(delta+cfg['margin']))
    agreement=match.mean() if key!='roll' else -match.mean()
    loss=loss+cfg['xf']*task(mod,cross,y,prior,x['z'].detach())+cfg['contrast']*margin-cfg['equiv']*agreement
    if probe:
        info['address_effect']=float((cross['z']-wrong).abs().mean())
        check(info['address_effect']>0,'No address intervention')
    return loss,info
