"""Residual score carried by the original label token, before paid retrieval."""
import torch
from torch import nn

from .ci26_policy import margin, start


def node_context(policy,s):
    state = start(s)
    m = margin(s,state)
    risk = policy.steps[0].approval.before(s,state)
    context = torch.cat((m.clamp(-5,5)[:,None].expand(-1,25,-1),risk[...,None],risk.sigmoid()[...,None]),-1)
    return m,context


def with_shift(s,change):
    # start() takes reason logits from original, action logits from calibrated p0.
    # Keep both representations consistent, including exact no-op and saturated cases.
    p = s['p0']
    valid = (p>0)&(p<1)&(change!=0)
    change = torch.where(valid,change,0.)
    candidate = (start(s)['z']+change).sigmoid().to(p)
    original = torch.cat((s['original'][:,:4],s['original'][:,4:]+change[:,4:]),1)
    return dict(s,p0=torch.where(valid,candidate,p),original=original)


class NodeInnovation(nn.Module):
    def __init__(self,weights):
        super().__init__()
        for key in ('direction','context','rms','scale','gate'):
            self.register_buffer(key,weights[key].detach().clone())

    def forward(self,s,policy,mode='live'):
        if mode not in ('live','off','reverse','ungated'):
            raise ValueError('Unknown node intervention')
        _,c = node_context(policy,s)
        score = (s['nodes']*self.direction).sum(-1)
        c = torch.cat((torch.ones_like(c[...,:1]),c),-1)
        expected = (c*self.context).sum(-1)
        r = ((score-expected)/self.rms).clamp(-4.,4.)
        delta = (self.scale*r).clamp(-1.5,1.5)
        if mode!='ungated':
            delta = delta*self.gate
        if mode=='off':
            delta = torch.zeros_like(delta)
        if mode=='reverse':
            delta = -delta
        return with_shift(s,delta)
