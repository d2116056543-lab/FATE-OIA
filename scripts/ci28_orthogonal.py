"""Read a complete second set conditioned on the first look. No label or donor at inference."""
import math

import torch
from torch import nn
from torch.nn import functional as F


K=64
ARMS=('static','query','orthogonal')


def remove_axis(x,axis):
    u=F.normalize(axis,dim=-1,eps=1.e-7).unsqueeze(-2)
    return x-(x*u).sum(-1,keepdim=True)*u


def rows(x,ids):
    return x[torch.arange(len(ids),device=x.device)[:,None,None],ids]


def pair_weights(base,y):
    # One weight for an unordered pair, even when the endpoint being tested is negative.
    diff=y[:,None]-y[None,:]
    margin=diff*(base[:,None]-base[None,:])
    same=(diff.abs().sum(-1,keepdim=True)==1)
    return diff.abs()*(1.+same.float())*torch.sigmoid(1.-2.*margin)


def order_loss(z,y,weights):
    p=weights*(y[:,None]>y[None,:])
    return ((p*F.softplus(z[None,:]-z[:,None])).sum((0,1))/p.sum((0,1)).clamp_min(1.e-6)).mean()


def endpoint(z,anchor,y,weights):
    # The opposing endpoint and the other three action energies stay fixed.
    l=F.softplus((1.-2.*y[:,None])*(z[:,None]-anchor[None,:]))
    return (weights*l).sum(1)/weights.sum(1).clamp_min(1.e-6)


@torch.no_grad()
def credit(live,alt,foreign_live,foreign_alt):
    # Neither candidate earns credit solely because its donor is bad. Include alt wins.
    diff=alt-live
    better=(diff>0)&(live<foreign_live)
    worse=(diff<0)&(alt<foreign_alt)
    return torch.where(better|worse,diff.clamp(-1.,1.),torch.zeros_like(diff))


def selector_loss(scores,live,alt,advantage):
    # Shared positions cancel. A repeated set is not a negative example.
    overlap=(live[...,None]==alt.unsqueeze(-2))
    left,right=~overlap.any(-1),~overlap.any(-2)
    n=left.sum(-1)
    gap=((scores.gather(-1,live)*left).sum(-1)-(scores.gather(-1,alt)*right).sum(-1))/n.clamp_min(1)
    weight=advantage.detach().abs()*(n>0)
    loss=F.softplus(-advantage.detach().sign()*gap)
    return ((weight*loss).sum(0)/weight.sum(0).clamp_min(1.e-6)).mean()


@torch.no_grad()
def first_view(head,raw):
    net=head.a
    w=(net.query@net.key).transpose(0,1)*net.layers.softmax(-1)[:,:,None]
    s=F.linear(raw.flatten(1,2),w.flatten(1)/8.)+F.linear(head.geo,net.loc)
    return (s/2.5).transpose(1,2)[:,:4].softmax(-1)


class SecondRead(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj=nn.Linear(1152,128,bias=False)
        self.key=nn.Linear(128,64,bias=False)
        self.query=nn.Parameter(torch.randn(4,64)/8.)
        self.cond=nn.Parameter(torch.zeros(4,128,64))
        self.rel=nn.Sequential(nn.Linear(4,16),nn.GELU(),nn.Linear(16,1,bias=False))
        self.choose_scale=nn.Parameter(torch.zeros(4))
        self.read=nn.Linear(256,96,bias=False)
        self.poles=nn.Parameter(torch.randn(4,2,96)/math.sqrt(96.))
        self.key_read=nn.Linear(96,64,bias=False)
        self.slots=nn.Parameter(torch.randn(4,2,64)/8.)
        self.read_scale=nn.Parameter(torch.zeros(4,2))
        self.empty=nn.Parameter(torch.zeros(4,2))
        self.gain=nn.Parameter(torch.zeros(4))

    def scene(self,raw,attention):
        x=self.proj(raw.detach().flatten(1,2))
        x=x-x.mean(1,keepdim=True)
        return x,(attention@x).detach()

    def route(self,x,axis,attention,geo,mode):
        # All arms have the same position prior. Only the adaptive arms see the
        # first read's visual vector. The common prior is itself image-dependent.
        if mode not in ARMS:
            raise ValueError('Unknown route')
        centered=geo[None,None,:,:2]-(attention@geo[:,:2]).unsqueeze(-2)
        rel=torch.cat((centered,centered[...,0:1].abs(),centered.square().sum(-1,keepdim=True)),-1)
        position=self.rel(rel).squeeze(-1)-2.*attention/attention.amax(-1,keepdim=True).clamp_min(1.e-12)
        q=self.query.unsqueeze(0)
        if mode!='static':
            q=q+torch.einsum('bad,adh->bah',F.layer_norm(axis,(128,)),self.cond)
        feat=x.detach().unsqueeze(1)
        if mode=='orthogonal':
            feat=remove_axis(feat,axis)
        score=(F.normalize(q,dim=-1).unsqueeze(2)*F.normalize(self.key(feat),dim=-1)).sum(-1)
        return score*(.5+5.5*self.choose_scale.sigmoid())[:,None]+position

    def consume(self,x,axis,ids,mode):
        v=rows(x,ids)
        rho=F.cosine_similarity(v,axis.unsqueeze(-2),dim=-1,eps=1.e-7)
        if mode=='orthogonal':
            v=remove_axis(v,axis)
        # All modes have the same value inputs, except for the explicit projection test.
        h=self.read(torch.cat((v,v*rho[...,None]),-1))
        h=F.gelu(F.layer_norm(h,(96,)))
        mag=F.softplus(torch.einsum('bakd,apd->bapk',h,self.poles))
        mag=mag*(v.norm(dim=-1)/math.sqrt(128.)).tanh().unsqueeze(-2)
        logits=torch.einsum('bakd,apd->bapk',F.normalize(self.key_read(h),dim=-1),F.normalize(self.slots,dim=-1))
        logits=logits*(.5+5.5*self.read_scale.sigmoid())[...,None]
        blank=self.empty[None,:,:,None].expand(len(x),-1,-1,1)+math.log(ids.size(-1))
        w=torch.cat((logits,blank),-1).softmax(-1)
        a,b=(mag*w[...,:-1]).sum(-1).unbind(-1)
        return (a-b)*self.gain,w[...,-1]


def candidates(score,eps1,eps2,progress):
    tau=.5*max(0.,1.-progress)
    return (score+tau*eps1).topk(K,-1).indices,(score+1.5*eps2).topk(K,-1).indices


def train_second(d,model,raw,attention,head,pred,y,donor,noise,progress,mode):
    y=y[:,:4].float()
    z=pred['z'][:,:4].detach()
    e=pred['energy'].detach()
    x,axis=model.scene(raw,attention)
    scores=model.route(x,axis,attention,head.geo,mode)
    idx,alt=candidates(scores.detach(),*noise,progress)
    value,empty=model.consume(x,axis,idx,mode)
    foreign=x.detach()[donor]
    wrong=model.consume(foreign,axis,idx,mode)[0]
    weights=pair_weights(z,y)
    with torch.no_grad():
        trial=model.consume(x,axis,alt,mode)[0]
        other=model.consume(foreign,axis,alt,mode)[0]
        # Changing only one binary unary adds exactly that delta to its own
        # marginal log odds; do not award credit for a different action's change.
        advantage=credit(*(endpoint(z+v,z,y,weights) for v in (value,trial,wrong,other)))
    route=selector_loss(scores,idx,alt,advantage)
    new=e+value@head.states.T
    final=d.marginal(new,head.states)
    truth=(y.long()*(1<<torch.arange(4,device=y.device))).sum(-1)
    read=.50*F.cross_entropy(new,truth)+.25*(order_loss(final,y,weights)+order_loss(z+value,y,weights))
    reject=F.relu(wrong.abs()-.15*value.detach().abs()).square().mean()+.04*wrong.square().mean()
    loss=read+.1*reject+.25*route
    diag=torch.stack((read,route,reject,(advantage>0).float().mean(),(advantage<0).float().mean(),
                      advantage.abs().mean(),value.abs().mean(),wrong.abs().mean(),empty.mean()))
    return loss,diag.detach()
