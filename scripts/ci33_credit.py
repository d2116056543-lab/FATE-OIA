"""Train sparse same-image addresses with a detached, within-head reading experiment."""
import math
import torch
from torch.nn import functional as F
import ci33_increment as diag
import ci33_witness as old
from ci29_parent import check

ARMS = ('original', 'dense', 'shuffle', 'benefit', 'content')
PLAN = dict(old.PLAN, primary='benefit', secondary='content', coefficient=.25,
            sharpen=.5, clump=.5, concentration=.2, key_cap=.35, extra_parameters=0,
            start=390, pilot_min_delta=.002, min_action_tp=8, min_raw=.492,
            min_reason=.5045, seed_shift=614707, min_address=20,
            target='single-checkpoint fixed-threshold deployed action BCE')


def score(mod, h, s, feat):
    m, f = h['detail'], h['field']
    c = s['c'].detach()
    def linear(j, x):
        return F.linear(x, m.path[j].weight.detach())
    u = linear(0, feat) + linear(1, c) + linear(2, feat * linear(3, c).tanh())
    delta = (F.gelu(diag.norm(u)) * m.aout.detach()).sum(-1)
    return mod.addon.marginal(s['energy'].detach() + delta @ f.states.T, f.states)


def readout(mod, h, s, feat, write):
    return old.action_mix(score(mod,h,s,feat)) + write.detach()


def cross_source(g, t):
    # A cyclic shift of sorted groups by the largest count is a bijection with no shared prefix.
    rng = torch.Generator(device=g.device).manual_seed(t+PLAN['seed_shift'])
    order = torch.randperm(len(g), generator=rng, device=g.device)
    order = order[torch.argsort(g[order], stable=True)]
    shift = int(torch.unique(g,return_counts=True)[1].max())
    check(shift*2 <= len(g), 'No cross-source permutation')
    j = torch.empty_like(order); j[order] = order.roll(shift)
    check((g[j] != g).all(), 'Sham shared prefix')
    return torch.cat((j,j+len(g)))


def experiment(mod, h, s, branch, y, groups, arm, t, probe):
    local, aux, z, both = branch
    n = len(y)//2; m = h['detail']
    q = diag.norm(m.aq + m.cond(s['c'].detach()))
    logits = (q @ s['k'].transpose(1,2)) / math.sqrt(q.size(-1))
    prob = logits.softmax(-1); mask = aux['aa'].detach()>0
    mass = (prob*mask).sum(-1)
    write = (both[:,:4]-z[:,:4]).detach()
    dense = readout(mod,h,s,prob @ s['v'].detach(),write)
    def bce(x):return F.binary_cross_entropy_with_logits(x,y[:,:4],reduction='none')
    cost = bce(dense)
    with torch.no_grad():
        base = bce(both[:,:4]); reduced = bce(readout(mod,h,s,aux['h']*mass[...,None],write))
        gain = (base-cost).relu(); unique = (torch.minimum(base,reduced)-cost).relu()
        gate = unique if arm=='content' else gain
        sharp = (base<=cost).float()
        if arm=='shuffle':
            j = cross_source(groups[:n], t); gate = gate[j]; sharp = sharp[j]
        if arm=='dense':
            gate = torch.ones_like(gain); sharp = torch.zeros_like(sharp)
        if probe:
            torch.testing.assert_close(q,s['live'],atol=0,rtol=0)
            torch.testing.assert_close(readout(mod,h,s,aux['h'],write),both[:,:4],atol=3.e-6,rtol=0)
            check((mask.sum(-1)==96).all() and (mass>0).all(),'Read budget')
            if arm=='shuffle':torch.testing.assert_close(gate.sort(0).values,gain.sort(0).values)
    miss = (gate*cost).sum()/gate.sum().clamp_min(1.e-6)
    focus = (-mass.clamp_min(1.e-8).log()*sharp).sum()/sharp.sum().clamp_min(1.)
    sp = logits.masked_fill(~mask,-torch.inf).softmax(-1)
    coarse = sp.unflatten(2,(144,25)).sum(-1)
    clump = (coarse-PLAN['concentration']).relu().square().sum(-1).mean()
    extra = miss if arm=='dense' else miss + PLAN['sharpen']*focus + PLAN['clump']*clump
    stats = torch.stack([v[:n].detach().sum(0) for v in (torch.ones_like(gain),mass,(gain>.05).float(),
        (unique>.05).float(),gain,unique,gate,sharp,base,cost,reduced)])
    if probe:
        blocked = [s['c'],s['energy'],s['r'],s['v'],m.rout,m.aout,m.rq.weight,*h['field'].parameters(),
                   *m.path.parameters(),*m.role.parameters()]
        vals=torch.autograd.grad(extra,blocked,allow_unused=True,retain_graph=True)
        check(all(v is None or not v.any() for v in vals),'Auxiliary leaked into evaluator')
        dl=torch.autograd.grad(extra,logits,retain_graph=True)[0]
        check(dl[~mask].norm()>0,'Missing tail gradient')
    return extra,stats


def backward(p,h,raw,y,groups,arm,t,probe):
    if arm=='original':
        loss,info,pairs=old.objective(p,h,raw,y,groups,'paired',True,probe)
        loss.backward()
        return loss.detach(),info,pairs
    m,f=h['detail'],h['field'];s=diag.extract(p.mod,h,raw,False)
    branch=diag.read(p.mod,h,s,s['live'])
    loss,_=diag.local_loss(p.mod,h,s['field'],y,groups,branch)
    main=diag.dual.task(p.mod,s['field'],y,f.prior)+loss
    extra,stats=experiment(p.mod,h,s,branch,y,groups,arm,t,probe)
    params=[m.kv.weight,m.pos.weight,m.aq,*m.cond.parameters()]
    aux=torch.autograd.grad(PLAN['coefficient']*extra,params,retain_graph=True)
    main.backward()
    with torch.no_grad():
        d=m.aq.size(-1); key=params[0].grad[:d]; a=aux[0][:d]
        factor=(PLAN['key_cap']*key.norm()/a.norm().clamp_min(1.e-12)).clamp(max=1.)
        info={}
        if probe:
            check(not aux[0][d:].any() and a.norm()>0 and aux[-1].norm()>0,'Gradient block')
            info=dict(blocked=True,tail=True,scale=float(factor),before=float(a.norm()/key.norm()),
                      after=float(factor*a.norm()/key.norm()),cosine=float(F.cosine_similarity(
                      a.flatten(),key.flatten(),dim=0)),query_ratio=float(factor*aux[-1].norm()/params[-1].grad.norm()))
            check(info['after']<=PLAN['key_cap']+1.e-6,'Unbounded key update')
        for param,g in zip(params,aux):param.grad.add_(factor*g)
        stats=torch.cat((stats,factor.expand(1,4)),0)
        return main.detach()+factor*PLAN['coefficient']*extra.detach(),info,stats
