"""Training-only cross-fitted offsets and paired content losses; no change to deployment cuts."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from fate_oia.engine.ci26_anchor import collect, cross_fit, source_folds
from fate_oia.engine.ci26_learn import balanced
from fate_oia.engine.ci26_losses import masked_mean
from fate_oia.models.ci26_policy import margin, take
from fate_oia.models.ci26_repair import valid_channels
from fate_oia.models.ci26_reserve import corroborate


class FoldReference:
    def __init__(self,root,step):
        names,m,y = collect(root,step+1)
        _,self.params,fold = cross_fit(m,y,names)
        self.names = set(names)
        self.stats = dict(fold_counts=np.bincount(fold).tolist(),parameters=self.params.tolist(),
                          step=step+1,scope='proposal only; no deployed offset')

    def batch(self,names,device):
        if len(names)!=len(set(names)) or not set(names)<=self.names:
            raise ValueError('Offset requested for a non-proposal or repeated row')
        return torch.as_tensor(self.params[source_folds(names)],device=device,dtype=torch.float32)


def conditioned(m,params):
    if params is None or params.shape!=(len(m),2,m.size(-1)):
        raise ValueError('Missing source-held-out reference')
    a,b = params.unbind(1)
    return (a+b*m.clamp(-10,10)).detach()


def predict_contrast(menu,obs):
    # The normalized quantity consumed by the writer is the difference, not the two levels.
    err = obs['values'].detach()-obs['mu']
    sigma = obs['sigma']
    mask = valid_channels(menu['op'],sigma.size(-1))&menu['legal'][...,None]
    level = masked_mean(err.square().mean(2),mask)
    residual = err[:,:,0]-err[:,:,1]
    pair = masked_mean(residual.square(),mask)
    nll = masked_mean(.5*(residual.detach()/sigma).square()+sigma.log(),mask)
    return pair+.25*level+nll,dict(mse=level,pair_mse=pair,nll=nll)


def disjoint_sites(reader,menu,turn):
    # Translate both poles by the same offset, preserving sub-cell offsets and operator.
    # Three distinct nonzero offsets suffice: a pair rules out at most two offsets.
    a = menu['centers']
    k = (turn*41+menu['index']*17)%143
    shifts = 1+(k[...,None]+torch.arange(3,device=a.device))%143
    options = (a[:,:,None]+shifts[...,None])%144
    ok = ~(options[...,None]==a[:,:,None,None,:]).any((-1,-2))
    idx = ok.long().argmax(2)
    cells = options.gather(2,idx[...,None,None].expand(-1,-1,1,2)).squeeze(2)
    return cells,reader.center[cells]+(menu['sites']-reader.center[a])


def swap_loss(proposal,menu,obs,dist,y,source,radius):
    # Compare the same instruction against another source's innovation. The question,
    # its pre-read context and the direction of the two poles remain fixed at each end.
    n,m = menu['index'].shape
    j = menu['question']
    gap = (dist[:,None]-dist[None,:]).abs()
    ok = (y[:,None]!=y[None,:]) & ((dist[:,None]>=0)==(dist[None,:]>=0))
    ok &= (source[:,None]!=source[None,:])[...,None] & (gap<=radius)
    feasible = ok.repeat_interleave(4,2) & menu['legal'][:,None] & menu['legal'][None,:]
    donor = gap.repeat_interleave(4,2).masked_fill(~feasible,torch.inf).argmin(1)
    use = feasible.any(1)
    swapped_e = obs['e'][donor,torch.arange(m,device=y.device)]
    swapped,_ = proposal(swapped_e,menu)
    if 'credit' in obs:
        swapped = corroborate(swapped,obs['credit'],proposal.beta)
    direction = 2*take(y,j)-1
    diff = direction*(obs['proposal']-swapped).gather(-1,j[...,None]).squeeze(-1)
    weights = use.unflatten(1,(25,4)).transpose(1,2)
    loss = balanced(F.softplus(-diff).unflatten(1,(25,4)).transpose(1,2),weights)
    return loss,dict(pairs=use.sum(),wins=((diff>0)&use).sum(),
                     action_pairs=use[:,:16].sum(),action_wins=((diff[:,:16]>0)&use[:,:16]).sum())


def proposal_loss(policy,s,st,t,menu,obs,y,source,params,turn,aligning):
    writer = policy.steps[t].proposal
    dist = margin(s,st)
    z = conditioned(dist,params)[:,None]
    use = menu['permission'] & menu['legal'][...,None]
    weight = use*(.2+torch.exp(-dist.abs()[:,None]))
    target = y[:,None].expand_as(obs['proposal'])
    def bce(delta):
        return F.binary_cross_entropy_with_logits(z+delta,target,reduction='none')
    d = obs['proposal']
    actual = bce(d)
    shadow,_ = writer.state_only(menu)
    direct = balanced(actual,weight)
    state = balanced(bce(shadow),weight)
    compare,counts = swap_loss(writer,menu,obs,dist,y,source,policy.opt['margin_radius'])
    cells,sites = disjoint_sites(policy.reader,menu,turn)
    valid = menu['legal']
    if t:
        overlap = (cells[...,None]==st['used'][:,None,None]).any(-1).sum(-1)
        valid = valid & ((overlap<2)|(menu['op']!=st['op'][:,None]))
    with torch.no_grad():
        # Hold keys and instruction fixed: only the purchased content is displaced.
        values = policy.reader.purchase(s,cells,menu['op'],valid,sites=sites)
        # A control moved onto the previous support cannot claim independent evidence.
        displaced = dict(menu,centers=cells,sites=sites) if policy.reserve else menu
        moved = policy.observe(s,st,t,displaced,valid,values=values)['proposal']
        benefit = bce(moved)-actual
    gap = balanced(bce(d-moved),weight*valid[...,None])
    j = menu['question']
    reward = benefit.gather(-1,j[...,None]).squeeze(-1)
    address = d.new_zeros(())
    if not aligning:
        alt = policy.rebind(s,st,t,dict(menu,centers=cells,sites=sites))
        diff = (menu['address_logp']-alt['address_logp']).mean(-1)
        # An externally pinned label peak cannot learn a log-probability for its own address.
        pinned = (menu['index']<16)&(menu['index']%4==0)
        diff = torch.where(pinned,menu['address_logp'][...,1]-alt['address_logp'][...,1],diff)
        address = masked_mean(F.softplus(-reward.sign()*diff),valid*reward.abs().clamp_max(.5))
    loss = direct+state+policy.repair['swap_weight']*compare+policy.repair['content_weight']*gap
    loss = loss+policy.repair['advantage_weight']*address
    return loss,dict(bce=direct,state_only=state,contrast=compare,content_loss=gap,address=address,
        live_bce_gain=balanced(bce(torch.zeros_like(d))-actual,weight),
        content_gain=balanced(benefit,weight*valid[...,None]),
        address_wins=((reward>0)&valid).sum(),address_pairs=valid.sum(),**counts)
