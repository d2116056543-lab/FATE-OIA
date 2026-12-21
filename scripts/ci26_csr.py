"""Matched-resolution, one-window conditional evidence probe for CI26."""
import math

import torch
from torch import nn
import torch.nn.functional as F

from ci26_dmrf import context, shift
from ci26_factor_bank import GROUPS, OWNER, TARGET
from ci26_native_read import local_field, same_support
from fate_oia.models.ci26_semantics import RAW_TO_GRAMMAR


def rectangles(index):
    if index.ndim != 1 or index.dtype != torch.long or ((index < 0) | (index > 5)).any():
        raise ValueError('Invalid scene window')
    x, y = (index % 3) * 320, (index // 3) * 360
    return torch.stack((x, y, x+640, y+360), -1)[:, None]


def grid(index):
    # Pixel centres, with align_corners=False. Vertical seam is at 22.5 coarse tokens.
    x = (torch.arange(80, device=index.device)+.5)/80
    y = (torch.arange(45, device=index.device)+.5)/45
    u = x[None, None, :] - 1 + .5*(index % 3)[:, None, None]
    v = y[None, :, None] - 1 + (index // 3)[:, None, None]
    return torch.stack(torch.broadcast_tensors(u, v), -1)


def crop_map(x, index):
    return F.grid_sample(x, grid(index), padding_mode='border', align_corners=False)


def gather_maps(s, reader):
    table = reader.priors[[4+j for j in RAW_TO_GRAMMAR]]
    edges = torch.stack([table[lo:hi].amax(0) for lo, hi in GROUPS])
    pr = torch.einsum('kpd,bdn->bkpn', edges, s['prior'])
    pr = pr / edges.sum(-1).clamp_min(1)[None, :, :, None]
    def logratio(v):
        return ((v+1.e-4).log()-(v.mean(-1, keepdim=True)+1.e-4).log()).clamp(-4,4)
    label = torch.stack([s['label_map'][:,4+lo:4+hi].mean(1) for lo,hi in GROUPS],1)
    action = s['label_map'][:,list(TARGET)]
    # A missing predicate contributes zero, never an invented counterexample.
    bias = .5*logratio(pr) + .5*logratio(label+action)[:,:,None]
    return bias.flatten(1,2).reshape(len(action),12,9,16)


def choose_window(bias, m):
    weight = torch.exp(-m[:,list(TARGET)].abs())
    for k,(lo,hi) in enumerate(GROUPS):
        weight[:,k] += torch.exp(-m[:,4+lo:4+hi].abs()).mean(1)
    # Fixed pilot acquisition rule; it sees only the low-resolution primary.
    evidence = bias.flatten(2).softmax(-1).reshape(len(m),6,2,9,16).mean(2)
    heat = (evidence*weight[:,:,None,None]).sum(1,keepdim=True)
    values = torch.stack([crop_map(heat,m.new_full((len(m),),i,dtype=torch.long)).mean((1,2,3))
                          for i in range(6)],1)
    return values.argmax(1), values


def condition(s,z,proj,index,bias):
    crop = crop_map(bias,index).reshape(len(z),6,2,3600)
    # The queries are fixed before seeing the requested pixels. Use the DINO space
    # of each layer, not an inner product between unrelated task and DINO bases.
    prior_w = crop.softmax(-1)
    raw = s['raw'].float()
    feature = raw.transpose(2,3).reshape(len(z),3*384,45,80)
    coarse = crop_map(feature,index).reshape(len(z),3,384,3600).transpose(2,3)
    prototype = torch.einsum('bkpn,blnd->bkpld',prior_w,coarse)
    prototype = prototype-coarse.mean(2)[:,None,None]
    query = F.normalize(prototype[:,:,0]-prototype[:,:,1]+.25*prototype.mean(2),dim=-1)
    ctx = torch.cat((context(s,z,proj), F.one_hot(index,6).float(),
                     (coarse.mean(2)@proj).flatten(1)),1)
    return ctx, query, crop


def pool(field,query,bias):
    affinity = torch.einsum('bkld,blnd->bkln',query,F.normalize(field,dim=-1))*math.sqrt(384)
    affinity = affinity-affinity.mean(-1,keepdim=True)
    affinity = (affinity/affinity.std(-1,keepdim=True).clamp_min(.05)).clamp(-4,4)
    weights = (torch.stack((affinity,-affinity),2)+bias[:,:,:,None]).softmax(-1)
    return torch.einsum('bkpln,blnd->bkpld',weights,field)


@torch.no_grad()
def observations(dino,low,images,index,query,bias,donor=None):
    hi,lo = same_support(low,images,rectangles(index))
    def encode(x):
        return pool(local_field(dino,x,6),query,bias)
    out = dict(hi=encode(hi),lo=encode(lo))
    if donor is not None:
        # Fixed recipient queries and forecast. Only replace the acquired RGB.
        other = (index+3)%6
        wrong,_ = same_support(low,images,rectangles(other))
        alien,_ = same_support(low[donor.cpu()],[images[i] for i in donor.tolist()],rectangles(index))
        out.update(wrong=encode(wrong),alien=encode(alien))
    return out


class WindowWriter(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.proj = nn.Parameter(torch.randn(3,384,width)/math.sqrt(384))
        self.mix = nn.Parameter(torch.zeros(6,3))
        self.pole = nn.Parameter(torch.zeros(6,2))
        self.a = nn.Parameter(.01*torch.randn(6,width))
        self.r = nn.Parameter(.01*torch.randn(21,width))
        self.interaction = nn.Linear(3,width,bias=False)

    def code(self,residual,m):
        h = torch.einsum('bkpld,ldw->bkplw',residual,self.proj)
        weights = self.pole.softmax(-1)*self.pole.new_tensor([1.,-1.])
        signed = torch.einsum('bkplw,kp->bklw',h,weights)
        # Orthogonal common/adjacent/deep contrasts. Gate using only pre-read state.
        basis = F.normalize(h.new_tensor([[1,1,1],[-1,0,1],[1,-2,1]]),dim=-1)
        v = torch.einsum('bklw,tl,kt->bkw',signed,basis,self.mix.softmax(-1))
        am = m[:,list(TARGET)].clamp(-4,4)
        rm = torch.stack([m[:,4+lo:4+hi].mean(1) for lo,hi in GROUPS],1).clamp(-4,4)
        gain = 1+.5*self.interaction(torch.stack([am,rm,am*rm/4],-1)).tanh()
        return gain*v/(1.+v.square().mean(-1,keepdim=True)).sqrt()

    def forward(self,residual,s,dep,m):
        h = self.code(residual,m)
        raw = 1.5*(h*self.a).sum(-1).tanh()
        act = shift(s,dep,raw).masked_fill(raw==0,0.)
        exp = 1.5*(h[:,list(OWNER)]*self.r).sum(-1).tanh()
        return torch.cat([act,exp],1)


def objective(delta,y,m,dep):
    # Fit signed improvement at the actual operating boundary. With p=F1/2
    # the expected value of adding one positive is zero at the reference F1.
    idx = [*TARGET,*range(4,25)]
    y,m = y[:,idx],m[:,idx].detach()
    f = dep['ref']['f'][idx].float().detach().clamp(.02,.98)
    w = (y*(2-f)+(1-y)*f)*(.1+(-m.abs()).exp())
    risk = F.softplus(-(2*y-1)*(m+delta))
    # An action with two admissible groups must not get double weight.
    w[:,:6] *= w.new_tensor([1.,1.,.5,.5,.5,.5])
    return torch.stack([(risk[:,sl]*w[:,sl]).sum()/w[:,sl].sum().clamp_min(.01)
                        for sl in (slice(6),slice(6,None))])
