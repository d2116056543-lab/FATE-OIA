"""Separated coarse addressing and purchased values. Rows/columns use the DINO 45x80 grid."""
from __future__ import annotations

import math
import torch
import yaml
from torch import nn
from torch.nn import functional as F
from pathlib import Path

WIDTH, CHANNELS, KEYS, HIST = 48, 16, 16 + 32 + 4 + 16, 48
DETAIL = 3*4*CHANNELS
NQ, OPTIONS = 25, 4


def take(x, indices):
    return x[torch.arange(len(x), device=x.device).view(-1, *([1]*(indices.ndim-1))), indices]


def coarse(x):
    return x.reshape(*x.shape[:-1], 9, 5, 16, 5).mean((-1,-3)).flatten(-2)


def refine(attention, cells, reader):
    # Keep all five offsets within the selected 5 x 5 block. No detail vector is read here.
    offsets = torch.tensor([-81,-80,-79,-1,0,1,79,80,81],device=attention.device)
    default = reader.center[cells]
    points = default[...,None]+offsets
    addresses = points[...,None]+reader.offset
    weights = attention.gather(-1,addresses.flatten(2)).reshape_as(addresses).sum(-1)
    best = weights.argmax(-1,keepdim=True)
    return torch.where(weights.amax(-1)>0,points.gather(-1,best).squeeze(-1),default)


def footprint(xy, weights):
    xy = xy.float().clamp(0,1)
    x, y = xy[...,0]*79, xy[...,1]*44
    lx, ly = x.floor(), y.floor()
    out = x.new_zeros(*x.shape[:-1], 3600)
    for dx, wx in [(0,1-x+lx),(1,x-lx)]:
        for dy, wy in [(0,1-y+ly),(1,y-ly)]:
            index = (ly+dy).clamp_max(44)*80+(lx+dx).clamp_max(79)
            out.scatter_add_(-1, index.long(), wx*wy*weights.float())
    return out


def directed(out):
    mass = footprint(out['ci_xy'], out['sampling_weights']).sum(-2)
    weight = out['bounded_contribution'].float()
    relevance = F.cosine_similarity(out['evidence_token'].float(),
                                    out['action_nodes_primary'].float().unsqueeze(2), dim=-1).softmax(2)
    role = (mass*relevance[...,None])[...,None,:] * torch.stack((weight.relu(),(-weight).relu()),-1)[...,None]
    return role, mass


def grammar_tables(names, path):
    cfg = yaml.safe_load(Path(path).read_text(encoding='utf8'))
    # Positive-only predicates contribute only where positively observed. An absent map is not negative evidence.
    observed = set('traffic_light_red traffic_light_green front_vehicle_close front_vehicle_far pedestrian_front '
                   'cyclist_front obstacle_front drivable_center drivable_left drivable_right vehicle_left '
                   'vehicle_right traffic_light_visible traffic_sign_visible open_left_gap open_right_gap'.split())
    links = torch.zeros(25,25,dtype=torch.bool)
    prior = torch.zeros(25,2,len(names))
    actions = {a['name']:int(i) for i,a in cfg['actions'].items()}
    for i, reason in cfg['reasons'].items():
        j = int(i)+4
        for a in reason['compatible_actions']:
            links[actions[a],j] = links[j,actions[a]] = True
        for s, group in enumerate(['positive_predicates','contradictory_predicates']):
            for name in reason[group]:
                if name in observed and name in names:
                    prior[j,s,names.index(name)] = 1
    prior[:4] = torch.einsum('aj,jsp->asp',links[:4,4:].float(),prior[4:]).clamp_max(1)
    return links, prior


def scene(out, p0, threshold, original, flip):
    role, mass = directed(out)
    # Global probe maps are already computed by Replay. They contain no new branch detail values.
    vis = coarse(out['global_attention'].float()).flatten(1,2)*3600
    prior = coarse(out['predicate_attention'].float())*out['predicate_probs'].float()[...,None]*3600
    signs = coarse(role)*3600
    common = signs.sum(2).mean(1, keepdim=True)
    diff = signs.sum(2)-common
    label_attention = out['label_attention'].float()
    return dict(p0=p0, tau=threshold, nodes=out['label_nodes'].float(), original=original, flip=flip,
                label_map=coarse(label_attention)*3600,label_attention=label_attention,
                visual=vis, prior=prior, role=signs, common=common, diff=diff, mass=mass,
                detail=out['ci_content'], old_xy=out['ci_xy'], old_points=out['ci_unpooled'],
                position=out['ci_position'], raw=out['patch_tokens_by_layer_raw'])


def start(s):
    p = s['p0']
    z = torch.cat((torch.logit(p[:,:4].clamp(1e-12,1-1e-12)),s['original'][:,4:]),1).float()
    return initial_state(p,z)


def initial_state(p,z):
    return dict(z=z, z0=z, p=p, h=z.new_zeros(len(p),HIST), spent=z.new_zeros(len(p),dtype=torch.long),
                used=torch.full((len(p),2),-1,device=p.device,dtype=torch.long), op=torch.full_like(p[:,0],-1,dtype=torch.long))


def signed_keys(s, mode='live'):
    channels = s['role']
    if mode == 'wrong_identity':
        channels = channels.roll(1,1).roll(1,2)
    if mode == 'wrong_sign':
        channels = channels.flip(3)
    per_action = channels.sum(2)
    common = per_action.mean(1,keepdim=True)
    diff = per_action-common
    # Preserve both the action-specific difference field and individual role identities.
    field = torch.cat((channels.flatten(1,3),common.flatten(1,2),diff.flatten(1,2)),1)
    return field, common, diff


class SceneReader(nn.Module):
    def __init__(self, names, cfg):
        super().__init__()
        links, priors = grammar_tables(names, cfg['primary']['reason_grammar'])
        self.register_buffer('links',links)
        self.register_buffer('priors',priors)
        cross = torch.tensor([[4,-1,-1,-1,-1],[0,-1,1,0,0],[0,0,0,-1,1],[0,1,1,-1,-1]],dtype=torch.float)
        self.register_buffer('cross',F.normalize(cross))
        self.register_buffer('helmert',F.normalize(torch.tensor([[-1.,0,1],[1.,-2,1]])))
        g = torch.Generator().manual_seed(2601)
        self.register_buffer('projection',torch.linalg.qr(torch.randn(384,CHANNELS,generator=g)).Q)
        self.register_buffer('role_proj',torch.linalg.qr(torch.randn(42,16,generator=g)).Q)
        self.register_buffer('offset',torch.tensor([0,-1,1,-80,80]))
        ids = torch.arange(144)
        self.register_buffer('center',(ids//16*5+2)*80+ids%16*5+2)
        self.register_buffer('coords',torch.stack((ids%16/15,ids//16/8,(ids%16/15-.5).abs(),(ids//16/8)**2),1))

    def keys(self,s,mode='live'):
        signed,common,diff = signed_keys(s,mode)
        role = signed.transpose(1,2) @ self.role_proj
        vis = s['visual'].transpose(1,2).log1p()
        priors = s['prior'].transpose(1,2).log1p()
        xy = self.coords.expand(len(vis),-1,-1)
        return torch.cat((vis,priors,xy,role.asinh()),2),common,diff

    def purchase(self, s, centers, op, active, mode='live', sites=None):
        # Only the paid rows gather vectors; STOP must not index a dummy location.
        rows, cols = active.nonzero(as_tuple=True)
        width = DETAIL+384 if getattr(self,'wide',False) else DETAIL
        if mode == 'old_points':
            value = self.old_contrast(s, rows, centers[rows,cols])
            result = value.new_zeros((*active.shape,2,width))
            result[rows,cols,: ,:DETAIL] = value
            return result
        selected = self.center[centers[rows,cols]] if sites is None else sites[rows,cols]
        locations = selected[...,None]+self.offset
        full = s['detail'][rows[:,None,None,None],torch.arange(3,device=rows.device)[None,None,:,None],
                           locations[:,:,None,:]].float()
        x = full @ self.projection
        spatial = torch.einsum('df,nplfc->npldc',self.cross,x).flatten(2)
        layers = torch.einsum('dl,nplfc->npdfc',self.helmert,x).flatten(2)
        layers = F.pad(layers,(0,DETAIL-10*CHANNELS))
        if mode == 'mean':
            value = x.mean(-2).repeat_interleave(4,2).flatten(2)
        else:
            operator = op[rows,cols]
            value = torch.where(operator[:,None,None].bool(),spatial,layers)
        if width>DETAIL:
            # Same paid 30 vectors. Retain the semantic layer contrast before random compression.
            wide = (full[:,:,2]-full[:,:,0]).mean(2)/math.sqrt(2)
            wide = wide.masked_fill(op[rows,cols][:,None,None].bool(),0)
            value = torch.cat((value,torch.zeros_like(wide) if mode=='mean' else wide),-1)
        result = value.new_zeros((*active.shape,2,width))
        result[rows,cols] = value
        return result

    def old_contrast(self,s,rows,centers):
        mass = coarse(s['mass'].flatten(1,2)).transpose(1,2)
        probes = mass[rows[:,None],centers].argmax(2)
        points = s['old_points'].flatten(1,2)[rows[:,None],probes].float()
        grid = 2*s['old_xy'].flatten(1,2)[rows[:,None],probes]-1
        pos = s['position'].float().T.reshape(1,384,45,80)
        loc = F.grid_sample(pos,grid.reshape(1,-1,1,2),align_corners=True)
        pure = (points-loc.squeeze(-1).transpose(1,2).reshape_as(points)) @ self.projection
        # Four paired contrasts per layer retain the unpooled 24-point source without its DC component.
        return ((pure[:,:,:,::2]-pure[:,:,:,1::2])/math.sqrt(2)).flatten(2)
