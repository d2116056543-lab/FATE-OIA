"""State-space readout, with one authorized focal bit per purchased observation."""
import torch
import torch.nn.functional as F
from torch import nn


def state_logits(original,flip,dep):
    x = .75*original[:,:4].double()+.25*flip.double()
    return ((x-dep['mean'])/dep['scale'] @ dep['coef'].double().T+dep['inter']).detach()


def edit(base,bits,shift):
    if base.ndim!=2 or bits.shape!=(base.shape[1],4) or shift.shape!=(len(base),4,base.shape[1]):
        raise ValueError('Bad combination axes')
    mask = bits.bool().T.unsqueeze(0)
    available = mask.any(-1)&(~mask).any(-1)
    yes,no = mask|~available[...,None],(~mask)|~available[...,None]
    def logits(x):
        return (torch.logsumexp(x.masked_fill(~yes,-torch.inf),-1)
                -torch.logsumexp(x.masked_fill(~no,-torch.inf),-1))
    z = base.detach().double()[:,None,:]
    centered = shift.double()-shift.double().mean(-1,keepdim=True)
    return (logits(z+centered)-logits(z)).masked_fill(~available,0.).to(shift.dtype)


class ContrastHead(nn.Module):
    def __init__(self,width,states,direct=False):
        super().__init__()
        self.direct = direct
        self.a = nn.Parameter(torch.zeros(4,width,1 if direct else states))
        self.r = nn.Parameter(torch.zeros(21,width))

    def forward(self,h,base,bits):
        a = torch.einsum('bjd,jdk->bjk',h[:,:4].detach(),self.a)
        # State range <= 1.5 bounds every induced log-odds change by 1.5.
        d = 1.5*a.squeeze(-1).tanh() if self.direct else edit(base,bits,.75*a.tanh())
        reason = 1.5*(h[:,4:]*self.r).sum(-1).tanh()
        return torch.cat((d,reason),-1)


def twin_loss(real,sham,y,margin,miss=False,anchor=None):
    gap = real-sham
    loss = F.softplus(-(2*y-1)*gap)
    if miss:
        extra = F.softplus(-margin[:,:4].detach()-gap[:,:4])
        loss = loss+F.pad(extra*((y[:,:4]>0)&(margin[:,:4]<0)),(0,21))
    if anchor is not None:
        # Stop rewarding deliberately bad comparisons. Only the observed score
        # receives the direction target. The displaced score is shrunk to zero.
        loss = .125*(real.square()+sham.square())-anchor.detach()*real
        loss = loss+.25*F.softplus(-(2*y-1)*(real-sham.detach()))
    return loss


def donors(m,source,edges):
    # Within-batch diagnostic only. Exact same question, original decision side,
    # train-derived absolute-margin decile and distinct source; no labels used.
    rank = (m.abs()[...,None]>edges.T[None]).sum(-1)
    eligible = ((rank[:,None]==rank[None]) & ((m[:,None]>=0)==(m[None]>=0))
                & (source[:,None]!=source[None,:])[...,None])
    gap = (m[:,None]-m[None,:]).abs().masked_fill(~eligible,torch.inf)
    return gap.argmin(1),eligible.any(1)
