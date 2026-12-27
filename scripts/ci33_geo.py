"""Paired geometry-value residual. Neither the address nor the deployed parent receives gradients."""
import torch
from torch import nn
from torch.nn import functional as F

ARMS = ('geo', 'no_geo', 'shuffled_geo', 'mean_only', 'no_safe', 'static')
PLAN = dict(primary='geo', controls=list(ARMS[1:]), activate=390, steps=1556,
            layers=[3,7,12], width=32, cells=96, dropout=.2, limit=1.5,
            lr=.00075, wd=.05, safety=.05, confidence=3., mirror=.25,
            parent='paired', isolation='detach support and signed parent; separate clipping',
            gate=dict(outer=8,cal=4,each_min=-2,outer_p=.05,max_abs_rate=.0015,
                      beat=['no_geo','shuffled_geo','static'],common_min=0,silent_min=0,
                      reported_min=0,compare_mixed='mean_only'))


def paired(delta):
    if len(delta)%2 or delta.shape[1:]!=(2,):
        raise ValueError('Expected stacked native and mirror left/right vectors')
    return .75*delta+.25*delta.roll(len(delta)//2,0).flip(1)


def canonical(g):
    if g.shape[1]!=2 or g.shape[-1]!=6:
        raise ValueError('Expected two sides and six geometric components')
    signs = g.new_tensor([[-1,1,1,-1,1,1],[1,1,1,1,1,1]])
    return g*signs[None,:,None,:]


@torch.no_grad()
def select(raw, geometry, attention):
    x=raw.detach().reshape(len(raw),-1,1152)
    if geometry.shape!=(x.shape[1],6) or attention.shape!=(len(raw),4,x.shape[1]):
        raise ValueError('Coordinates and query addresses do not refer to the same cells')
    w, ix=attention.detach()[:,2:4].topk(PLAN['cells'],dim=-1)
    tokens=x[torch.arange(len(raw),device=raw.device)[:,None,None],ix]
    return tokens,canonical(geometry[ix]),w


def permute(g,seed):
    # A random single cycle uniformly reassigns coordinates with no fixed points.
    gen=torch.Generator(device=g.device).manual_seed(2347001+int(seed))
    order=torch.rand(g.shape[:-1],device=g.device,generator=gen).argsort(-1)
    ix=torch.empty_like(order).scatter_(-1,order,order.roll(1,-1))
    return g.gather(2,ix[...,None].expand_as(g))


class LateralRead(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj=nn.ModuleList([nn.Linear(384,32,bias=False) for _ in range(3)])
        self.scale=nn.Linear(6,96,bias=False)
        self.shift=nn.Linear(6,96,bias=False)
        self.fuse=nn.Linear(192,64,bias=False)
        self.out=nn.Linear(64,1,bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self,support,arm='geo',seed=0):
        if arm not in ARMS:
            raise ValueError('Unknown control')
        x,g,w=support
        if arm=='shuffled_geo':g=permute(g,seed)
        if arm=='no_geo':g=torch.zeros_like(g)
        u=F.layer_norm(torch.cat([p(v) for p,v in zip(self.proj,x.chunk(3,-1))],-1),(96,))
        v=u*(1+self.scale(g).tanh())+self.shift(g)
        mean=(v*w[...,None]).sum(2)
        peak=(v*(w/(w.amax(2,keepdim=True)+1.e-6))[...,None]).amax(2)
        if arm=='mean_only':peak=torch.zeros_like(peak)
        h=F.gelu(F.layer_norm(self.fuse(torch.cat((mean,peak),-1)),(64,)))
        if self.training:
            gen=torch.Generator(device=x.device).manual_seed(8942001+int(seed))
            keep=1.-PLAN['dropout']
            h=h*(torch.rand(h.shape,device=x.device,generator=gen)<keep)/keep
        return PLAN['limit']*(self.out(h).squeeze(-1)/PLAN['limit']).tanh()


def penalty(live,static,field,cut):
    v=live.detach(); same=((v>=cut)==(static.detach()>=cut))&((v>=cut)==(field.detach()>=cut))
    return 1.+PLAN['confidence']*same*((v-cut).abs()-1.).sigmoid()


def objective(delta,live,truth,safe,arm):
    d=paired(delta)
    bce=F.binary_cross_entropy_with_logits(live.detach()+d,truth.float())
    w=1. if arm=='no_safe' else safe.detach()
    return 2*bce+PLAN['safety']*(w*d.square()).mean()
