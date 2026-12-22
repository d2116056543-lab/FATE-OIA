"""Train the actual two sparse readers before locking the primary, not a proxy heatmap."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from fate_oia.engine.ci26_learn import balanced
from fate_oia.engine.ci26_locked import locked_challenge
from fate_oia.engine.ci26_losses import masked_mean
from fate_oia.models.ci26_policy import choose, margin
from fate_oia.models.ci26_repair import build_policy, valid_channels
from fate_oia.models.ci26_scene import initial_state, scene


def attach(model, cfg, opt):
    if not opt['repair']['aligned'] or opt['repair'].get('reserve'):
        raise ValueError('Joint observation requires aligned addresses without deferred credit')
    # Preserve Replay initialization and its RNG stream. Route and approval have no
    # calibrated outcomes yet; they are deliberately absent from this optimizer.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(262712)
        student = build_policy(model.foundation.predicate_head.names,cfg,opt)
    for step in student.steps:
        del step.route, step.approval, step.proposal.shadow
    model.foundation.trunk.acquisition = student.to(next(model.parameters()).device)


def transfer(student, policy):
    source = student.state_dict()
    bad = policy.load_state_dict(source,strict=False)
    if bad.unexpected_keys or any(not any(k in name for k in ('.route.', '.approval.', '.proposal.shadow.'))
                                  for name in bad.missing_keys):
        raise ValueError(bad)
    actual = policy.state_dict()
    if not all(torch.equal(v,actual[k]) for k,v in source.items()):
        raise RuntimeError('A jointly trained reader tensor was reset')
    return len(source)


def primary_scene(out, tau):
    # Protect the no-read endpoint: there is no incentive to make it worse to earn gain.
    z = torch.cat((out['action_logits_final'],out['reason_logits_final']),1).detach().float()
    keep = {'predicate_attention','predicate_probs','label_attention','label_nodes','ci_content'}
    src = {k:(v.detach() if torch.is_tensor(v) and k not in keep else v) for k,v in out.items()}
    return scene(src,z.sigmoid(),tau,z,z[:,:4])


def sample_questions(menu,turn):
    # The guided layer read is always exposed. Rotate the other three operators.
    base = torch.arange(25,device=menu['index'].device)*4
    alt = 1+((base//4+turn)%3)
    ids = torch.stack((base,base+alt),-1).flatten().expand(len(menu['index']),-1)
    return choose(menu,ids)


def guided_loss(policy,s,st,t,y,turn):
    menu = sample_questions(policy.menu(s,st,t),turn)
    legal = menu['legal']
    obs = policy.observe(s,st,t,menu,legal)
    dims = valid_channels(menu['op'],obs['sigma'].size(-1)) & legal[...,None]
    error = obs['values'].detach()-obs['mu']
    residual = (error[:,:,0]-error[:,:,1]).detach()
    sigma = obs['sigma']
    prediction = masked_mean(error.square().mean(2)+.5*(residual/sigma).square()+sigma.log(),dims)
    target = y[:,None].expand_as(obs['proposal'])
    allowed = menu['permission'] & legal[...,None]
    z = st['z'].detach()[:,None]
    bce = F.binary_cross_entropy_with_logits(z+obs['proposal'],target,reduction='none')
    prior = F.binary_cross_entropy_with_logits(z.expand_as(target),target,reduction='none')
    weight = allowed*(.25+torch.exp(-margin(s,st).detach().abs()[:,None]))
    # Give the two tasks equal mass, including the partner of a question.
    writer = balanced(bce,weight)
    rank,hard,wins,pairs = locked_challenge(policy,s,st,t,menu,obs,y)
    info = dict(predict=prediction.detach(),writer=writer.detach(),rank=rank.detach(),
                wins=wins,pairs=pairs,hard=hard.detach())
    for key,sl in [('act',slice(4)),('exp',slice(4,25))]:
        info[key+'_gain'] = masked_mean((prior-bce).detach()[...,sl],allowed[...,sl])
        info[key+'_move'] = masked_mean(obs['proposal'].detach()[...,sl].abs(),allowed[...,sl])
    loss = writer+.2*(rank+hard)+.1*prediction
    return loss,info,menu,obs


def coupled_loss(policy,s,y,turn):
    s = dict(s,p0=s['p0'].detach(),original=s['original'].detach())
    # Before calibration p0 is sigmoid(original). FP32 can round it to 1;
    # inverting that probability would inject infinity into both ranking losses.
    st = initial_state(s['p0'],s['original'].float())
    first,a,menu,obs = guided_loss(policy,s,st,0,y,turn)
    # No labels or unseen values choose the prefix. Withhold any written logits
    # until calibrated authorization exists. Only the purchased observation can
    # condition the second scorer; retain its gradient back to the first writer.
    near = menu['margin'].detach().abs().neg().masked_fill(~menu['legal'],-torch.inf)
    selected = torch.multinomial(near.softmax(-1),1)
    ins = choose(menu,selected)
    read = choose(obs,selected)
    fixed = dict(z=st['z'][:,None],p=st['p'][:,None])
    hist = policy.advance(st,ins,read,fixed)
    second,b,_,_ = guided_loss(policy,s,hist,1,y,turn+1)
    return .5*(first+second), {**{'r1_'+k:v for k,v in a.items()},**{'r2_'+k:v for k,v in b.items()}}


def train_observation(model,out,y,cfg,turn):
    tau = y.new_tensor([.5]*4+cfg['stage_c']['reason_threshold_prior'])
    s = primary_scene(out,tau)
    return coupled_loss(model.foundation.trunk.acquisition,s,y,turn)


def probe_gradients(model, loss):
    trunk = model.foundation.trunk
    targets = dict(label_qk=trunk.key_proj.weight, predicate_qk=model.foundation.predicate_head.key_proj.weight,
                   semantic_value=trunk.value_proj.weight, local_value=model.action_evidence.layer_projections[0].weight)
    for t,step in enumerate(trunk.acquisition.steps):
        targets['address%d'%t] = step.proposal.nominate.poles.weight
        targets['writer%d'%t] = step.proposal.content.weight
        targets['prediction%d'%t] = step.predict.mean[-1].weight
    targets['history'] = trunk.acquisition.steps[1].proposal.nominate.history.weight
    g = torch.autograd.grad(loss,list(targets.values()),retain_graph=True,allow_unused=True)
    return {name:float(x.detach().float().norm()) if x is not None else 0. for name,x in zip(targets,g)}
