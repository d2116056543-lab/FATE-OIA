"""Sparse first-read intervention. The scorer may see coarse maps, not local values."""
import math

import torch
import torch.nn.functional as F


def scores(policy,s,ins):
    from fate_oia.models.ci26_scene import take,WIDTH
    from fate_oia.models.ci26_semantics import orient
    net = policy.steps[0].proposal.nominate
    if not (net.aligned and net.use_map):
        raise ValueError('Expected aligned guided read')
    keys,common,diff = policy.reader.keys(s)
    geometry = orient(policy.reader,common+take(diff,ins['source']))
    prior = policy.reader.priors
    field = torch.einsum('jsp,bpk->bjsk',prior,s['prior'])/prior.sum(-1).clamp_min(1)[None,:,:,None]
    def relative(x):
        return ((x+1.e-4).log()-(x.mean(-1,keepdim=True)+1.e-4).log()).clamp(-4,4)
    hint = .5*(relative(field)+relative(geometry.clamp_min(0)))
    q = ins['query']
    poles = net.poles(q).reshape(len(q),25,2,WIDTH)
    def dot(x):
        return torch.einsum('bjpd,bkd->bjpk',poles,x)/math.sqrt(WIDTH)
    focus = s['label_map'].log1p().clamp_max(4.)
    score = dot(net.key(keys[:,:,:16]))+dot(net.scene_key(keys))+net.rho(q).sigmoid()[...,None]*hint
    score = score+torch.stack((focus,-.25*focus),2)
    selected = score.gather(-1,ins['centers'][...,None]).squeeze(-1)
    torch.testing.assert_close(selected,ins['score'],rtol=1.e-5,atol=1.e-5)
    return score,keys


def complement(score,keys,penalty=2.):
    # Alternate the two directed poles. The first two centers are always the original pair.
    if score.ndim!=4 or score.shape[2:]!=(2,144) or keys.shape[:2]!=(len(score),144):
        raise ValueError('Expected [B,Q,2,144] and aligned [B,144,D]')
    b,q = score.shape[:2]
    grid = torch.arange(144,device=keys.device)
    rows = torch.arange(b,device=keys.device)[:,None]
    xy = torch.stack((grid//16,grid%16),1).float()
    spatial = torch.exp(-torch.cdist(xy,xy).square()/8.)
    centered = F.normalize(keys-keys.mean(1,keepdim=True),dim=2)
    similarity = .5*spatial+.5*(centered@centered.transpose(1,2)).clamp(0,1)
    blocked = torch.zeros((b,q,144),device=keys.device,dtype=torch.bool)
    overlap = torch.zeros_like(score[:,:,0])
    unit = score.std(-1,unbiased=False).clamp_min(1.e-4)
    picked = []
    for step in range(10):
        pole = step%2
        gain = score[:,:,pole]
        if step>=2:
            gain = gain-penalty*unit[:,:,pole,None]*overlap
        k = gain.masked_fill(blocked,-torch.inf).argmax(-1)
        blocked = blocked | (grid==k[...,None])
        overlap = torch.maximum(overlap,similarity[rows,k])
        picked.append(k)
    return torch.stack(picked,-1).reshape(b,q,5,2).transpose(2,3)


def move_sites(sites):
    # A bijection within the same coarse row and lateral third, preserving fine offset.
    col = sites%80//5
    start = torch.where(col<6,0,torch.where(col<11,6,11))
    width = torch.where(col<6,6,5)
    new_col = start+(col-start+width//2)%width
    return sites+5*(new_col-col)


def locations(policy,s,ins):
    from fate_oia.models.ci26_scene import refine
    score,keys = scores(policy,s,ins)
    reader = policy.reader
    def allocate(scale):
        ids = complement(score,keys,scale)
        if not torch.equal(ids[...,0],ins['centers']):
            raise AssertionError('Ranked pair not preserved')
        xy = refine(s['label_attention'],ids.flatten(2),reader).reshape_as(ids)
        if not torch.equal(xy[...,0],ins['sites']):
            raise AssertionError('Anchor drift')
        return xy
    fixed = torch.tensor([[2,5,8,11,14],[2,5,8,11,14]],device=keys.device)
    fixed = reader.center[fixed+torch.tensor([[3],[6]],device=keys.device)*16]
    local = ins['sites'][...,None]+reader.offset
    diverse = allocate(2.)
    return dict(local=local,static=fixed.expand_as(local),top=allocate(0.),diverse=diverse)


def measure(field,sites):
    # Same two poles, five positions per pole, and three depths in every arm.
    rows = torch.arange(len(field),device=sites.device)[:,None,None,None,None]
    layers = torch.arange(3,device=sites.device)[None,None,None,:,None]
    raw = field[rows,layers,sites[:,:,:,None,:]].float()
    normalized = F.normalize(raw,dim=-1)
    similarity = (normalized.sum(-2).square().sum(-1)-5.)/20.
    value = F.normalize(raw.mean(-2),dim=-1).flatten(2)
    return value,similarity.mean((2,3))
