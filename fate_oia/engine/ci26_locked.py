"""Train-side, same-context and equal-area alternatives for address supervision."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from fate_oia.engine.ci26_losses import masked_mean
from fate_oia.models.ci26_scene import take


def displaced(reader, ins, st):
    centers, sites = ins['centers'], ins['sites']
    b, n, _ = centers.shape
    choices = torch.arange(144, device=sites.device)
    def band(x):
        return (x//16)*3+(x%16)*3//16
    exclude = torch.cat((centers,st['used'][:,None].expand(b,n,2)),dim=-1)
    valid = ((band(choices)==band(centers)[...,None]) &
             ~(choices==exclude[...,None]).any(2,keepdim=True))
    # Uniform without replacement within each support band; do not favour its left edge.
    ranks = torch.rand(valid.shape,device=sites.device).masked_fill(~valid,-1.)
    pos = ranks[:,:,0].argmax(-1)
    neg = ranks[:,:,1].masked_fill(choices==pos[...,None],-1.).argmax(-1)
    other = torch.stack((pos,neg),-1)
    ok = valid.gather(-1,other[...,None]).squeeze(-1).all(-1)&(pos!=neg)
    return other, sites-reader.center[centers]+reader.center[other], ok


def rank_locked(score, alternative, live_error, moved_error, valid, extra=None):
    # Only teach the site scorer. No gradient rewards making the sham worse.
    gain = (moved_error-live_error).detach()
    weight = valid*gain.abs().clamp_max(.5)
    if extra is not None:
        weight = weight*extra.detach()
    rank = masked_mean(F.softplus(-gain.sign()*(score-alternative).mean(-1)),weight)
    return rank, gain


def locked_challenge(policy,s,st,t,menu,obs,y):
    cells,sites,ok = displaced(policy.reader,menu,st)
    alt = policy.rebind(s,st,t,dict(menu,centers=cells,sites=sites))
    valid = menu['legal'] & alt['legal'] & ok
    j = menu['question']
    target = take(y,j)
    def loss(d):
        z = take(st['z'],j).detach()+d.gather(-1,j[...,None]).squeeze(-1)
        return F.binary_cross_entropy_with_logits(z,target,reduction='none')
    with torch.no_grad():
        control = policy.reader.purchase(s,cells,menu['op'],valid,sites=sites)
        sham = policy.observe(s,st,t,menu,valid,values=control)
        factual = loss(obs['proposal'])
        moved = loss(sham['proposal'])
        prior = F.binary_cross_entropy_with_logits(take(st['z'],j),target,reduction='none')
    rank,gain = rank_locked(menu['address_logp'],alt['address_logp'],factual,moved,valid)
    # Supervise the factual writer on failures; never backpropagate through a control.
    improve = masked_mean(loss(obs['proposal']), valid*((factual>prior)|(gain<0)))
    return rank,improve,((gain>0)&valid).sum(),valid.sum()
