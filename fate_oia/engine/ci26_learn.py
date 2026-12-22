"""Training-only observations. No ground truth is supplied to the acquisition policy."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from fate_oia.engine.ci26_base import prefix, object_sha256
from fate_oia.engine.ci26_losses import masked_mean, paired_loss, replay_future
from fate_oia.models.ci26_policy import choose, start, margin, utility, take
from fate_oia.models.ci26_repair import valid_channels

ORDER = ((0,'predict'),(0,'proposal'),(0,'approval'),(0,'warm'),
         (1,'predict'),(1,'proposal'),(1,'approval'),(1,'route'),(0,'route'))


def order(opt):
    if not opt['repair'].get('residual'):
        return ORDER
    return tuple((t,part) for t,name in ORDER for part in
                 (('proposal','realign','write') if name=='proposal' else (name,)))


def module_name(stage):
    return {'warm':'route','realign':'predict','write':'proposal'}.get(stage,stage)


def reader_splits(ds,groups,config):
    result = {k:list(v) for k,v in groups.items()}
    roles = ('proposal','approval','route')
    sizes = config['base_only_fractions']
    if len(sizes)!=3 or abs(sum(sizes)-1)>1.e-6 or min(sizes)<=0:
        raise ValueError('Invalid reader split')
    sources = {}
    for i in groups['base_only']:
        sources.setdefault(prefix(ds.samples[i].file_name),[]).append(i)
    ordered = sorted(sources,key=lambda key:object_sha256([config['reader_salt'],key]))
    lower = 0
    for k,role in enumerate(roles):
        upper = round(len(ordered)*sum(sizes[:k+1]))
        result[role].extend(i for group in ordered[lower:upper] for i in sources[group])
        lower = upper
    owners = {}
    for role in (*roles,'C'):
        for i in result[role]:
            source = prefix(ds.samples[i].file_name)
            if owners.setdefault(source,role)!=role:
                raise ValueError('Reader source overlap')
    if sorted(sum([result[k] for k in (*roles,'C')],[]))!=sorted(groups['B']):
        raise ValueError('Incomplete reader coverage')
    return result


def activate(policy,t,stage):
    policy.eval().requires_grad_(False)
    policy.zero_grad(set_to_none=True)
    part = getattr(policy.steps[t],module_name(stage))
    if stage=='route' and not t:
        policy.navigation_ready.fill_(True)
        part = part.navigation
    part.train().requires_grad_(True)
    if stage=='write':
        part.nominate.eval().requires_grad_(False)
    if stage=='warm':
        part.navigation.requires_grad_(False)
    return [p for p in part.parameters() if p.requires_grad]


def balanced(values,mask):
    # One unit per task. A frequent partner must not outweigh 21 independently asked questions.
    result = []
    for sl in (slice(0,4),slice(4,25)):
        w = mask[...,sl].float()
        total = w.reshape(-1,w.shape[-1]).sum(0)
        terms = (w*values[...,sl]).reshape(-1,w.shape[-1]).sum(0)/total.clamp_min(1.e-6)
        result.append(terms.sum()/(total>0).sum().clamp_min(1))
    return sum(result)*.5


@torch.no_grad()
def prefix_state(policy,s,ref):
    st = start(s)
    first,go,_ = policy.select(s,st,0,ref)
    menu = policy.menu(s,st,0)
    eps = policy.repair['explore_first']
    probability = torch.where(go,torch.full_like(go,eps,dtype=torch.float),1.)
    explore = torch.rand_like(probability)<probability
    idx = torch.randint(menu['index'].size(1),first['index'].shape,device=go.device)
    random = choose(menu,idx)
    if policy.reserve:
        # Exploration changes which evidence is bought, never its authorization rules.
        random['permission'] = take(policy.price(s,st,0,menu,ref)['grant'],idx)
    inst = {k:torch.where(explore.view(-1,*[1]*(v.ndim-1)),random[k],v) for k,v in first.items()}
    mass = probability/float(menu['index'].size(1))
    exact = (inst['index']==first['index']).squeeze(1) & (inst['permission']==first['permission']).all((1,2))
    mass = mass + (1-probability)*exact.float()
    result,record = policy.perform(s,st,0,inst,inst['legal'][:,0],ref)
    return result,dict(first=inst['index'],first_prob=mass[:,None],first_explored=explore,first_would_buy=go,
        first_approved=record['decision']['approved'],first_centers=inst['centers'],first_sites=inst['sites'],
        first_proposal=record['obs']['proposal'])


def address_challenge(policy,s,st,t,menu,obs,y):
    if policy.repair.get('aligned'):
        from fate_oia.engine.ci26_locked import locked_challenge
        return locked_challenge(policy,s,st,t,menu,obs,y)
    # Score the same question, operator, partner and fee at another real address.
    n,m = menu['index'].shape
    a = torch.randint(144,(n,m),device=y.device)
    b = (a+torch.randint(1,144,(n,m),device=y.device))%144
    alt = policy.rebind(s,st,t,dict(menu,centers=torch.stack((a,b),-1)))
    other = policy.observe(s,st,t,alt,alt['legal'])
    j = menu['question']
    target = take(y,j)
    def loss(d):
        logit = take(st['z'],j)+d.gather(-1,j[...,None]).squeeze(-1)
        return F.binary_cross_entropy_with_logits(logit,target,reduction='none')
    a_loss, b_loss = loss(obs['proposal']),loss(other['proposal'])
    valid = menu['legal']&alt['legal']
    gain = (b_loss-a_loss).detach()
    diff = (menu['address_logp']-alt['address_logp']).mean(-1)
    rank = masked_mean(F.softplus(-gain.sign()*diff),valid*gain.abs().clamp_max(.5))
    return rank,masked_mean(b_loss,valid),((gain>0)&valid).sum(),valid.sum()


def proposal_loss(policy,s,st,t,menu,obs,y,source,use):
    d = obs['proposal']
    legal,step = menu['legal'],policy.steps[t]
    target = y[:,None].expand_as(d)
    focal = F.one_hot(menu['question'],25).bool()
    weight = use.float()*(.2+torch.exp(-margin(s,st).abs()[:,None]))
    def bce(shift):
        return balanced(F.binary_cross_entropy_with_logits(st['z'][:,None]+shift,target,reduction='none'),weight)
    b = st['p']>=s['tau']
    compare,info = paired_loss(d*focal,dict(menu,permission=focal),y,b,margin(s,st),source,policy.opt['margin_radius'])
    pseudo,_ = step.proposal.state_only(menu)
    direct,shadow = bce(d),bce(pseudo)
    temp = policy.repair['tau_temperature']
    near = margin(s,st).abs()<=step.proposal.beta
    hinge = F.softplus(-(2*target-1)*(margin(s,st)[:,None]+d)/temp)*temp
    boundary = balanced(hinge,weight*near[:,None])
    address,alt,wins,pairs = address_challenge(policy,s,st,t,menu,obs,y)
    loss = direct+shadow+policy.opt['contrast_weight']*compare+policy.repair['margin_weight']*boundary
    loss = loss+policy.repair['advantage_weight']*(address+alt)
    return loss,dict(bce=direct,state_only=shadow,contrast=compare,boundary=boundary,address=address,
                     address_wins=wins,address_pairs=pairs,**info)


def approve_loss(policy,s,st,t,menu,obs,y,use,prior_rows=None):
    step = policy.steps[t]
    risk = step.approval
    pre,post = risk.before(s,st),risk.after(s,st,menu,obs)
    # The assessor must not optimize the proposal used as its control.
    with torch.no_grad():
        shadow = policy.observe(s,st,t,menu,menu['legal'],'state_only')
    before = risk.shadow.before(s,st)
    after = risk.shadow.after(s,st,menu,shadow)
    target = y[:,None].expand_as(post)
    def score(z,shift):
        weights = use
        if policy.taskwise:
            base = (st['p']>=s['tau'])[:,None]
            crossing = (((st['z'][:,None]+shift).sigmoid()>=s['tau'])!=base) & (shift!=0)
            # Emphasis is a function of the frozen proposal, never the label or its correctness.
            weights = use*(1.+policy.repair['crossing_weight']*crossing.float())
        return balanced(F.binary_cross_entropy_with_logits(z,target,reduction='none'),weights)
    rows = torch.ones_like(y) if prior_rows is None else prior_rows[:,None].expand_as(y)
    a = balanced(F.binary_cross_entropy_with_logits(pre,y,reduction='none'),rows)
    b = score(post,obs['proposal'])
    control = score(after,shadow['proposal'])+balanced(F.binary_cross_entropy_with_logits(before,y,reduction='none'),rows)
    with torch.no_grad():
        d = obs['proposal']
        step.route.scale_sum.add_((d.abs()*use).sum((0,1)))
        step.route.scale_count.add_(use.sum((0,1)))
        cut = st['p']>=s['tau']
        crossing = (((st['z'][:,None]+d).sigmoid()>=s['tau'])!=cut[:,None]) & use & (d!=0)
    return a+b+control,dict(pre=a,post=b,shadow=control,exposed=use.sum()),dict(
        pre=pre.sigmoid(),post=post.sigmoid(),direction=cut,crossing=crossing)


def immediate_loss(policy,s,st,t,ref,menu,obs,y):
    price = policy.price(s,st,t,menu,ref)
    with torch.no_grad():
        d = policy.approve(s,st,t,menu,obs,ref)
        base = st['p']>=s['tau']
        shift = obs['proposal']
        cross = (((st['z'][:,None]+shift).sigmoid()>=s['tau'])!=base[:,None]) & (shift!=0)
        delta = (d['p']>=s['tau']).float()-base[:,None].float()
        valid = menu['legal'][...,None]
        mask = price['direct']&valid
        changed = delta!=0
        # Undo is its own executable event, even if no new proposal crosses the cut.
        rollback = (base!=(s['p0']>=s['tau']))[:,None] & mask
        possible = (cross|rollback)&mask
        if (changed&valid&~possible).any():
            raise AssertionError('Missing support in reach model')
        direction = 1-2*base[:,None].float()
        tendency = torch.sigmoid(direction*shift/policy.repair['tau_temperature'])
        gold = y[:,None].expand_as(shift)
        realized = utility(delta,gold,ref)
    def score(k,target,weight):
        conditional = price[k].gather(-1,gold.long()[...,None]).squeeze(-1)
        return balanced(F.binary_cross_entropy_with_logits(conditional,target.float(),reduction='none'),weight)
    crossing = score('cross_logit',possible,mask)
    approved = score('accept_logit',changed,possible)
    dense = score('soft_logit',tendency,mask&menu['permission'])
    # Four alternatives for one label get a centred, same-fee challenge.
    errors = (price['raw']-realized).unflatten(1,(25,4))
    weights = menu['legal'].view(len(y),25,4,1).float()
    centered = errors-(errors*weights).sum(2,keepdim=True)/weights.sum(2,keepdim=True).clamp_min(1)
    contrast = masked_mean(F.smooth_l1_loss(centered,torch.zeros_like(centered),reduction='none'),weights)
    loss = crossing+approved+policy.repair['direct_aux']*dense+policy.repair['advantage_weight']*contrast
    events = dict(approved=d['approved'],crossing=cross,undo=d['undo'],reachable=mask,
                  unsupported=cross&~d['risk_support'][:,None],rejected_risk=cross&~changed&mask,
                  prediction=price['raw'],terminal=realized,g=price['g'],grant=price['grant'],
                  risk=price['p'][:,0],scale=price['scale'].expand(len(y),-1))
    return loss,dict(reach=crossing,accept=approved,dense=dense,contrast=contrast,changed=changed.sum(),
                     reachable=mask.sum(),paid=menu['legal'].sum(),act_changed=changed[:,:,:4].sum(),
                     exp_changed=changed[:,:,4:].sum()),events


def path_changes(now,plan,final):
    def by_task(delta):
        return torch.stack((delta[...,:4].any(-1),delta[...,4:].any(-1)),-1)
    return torch.stack((by_task(plan!=now),by_task(final!=plan)),-2)


def continuation_loss(policy,s,st,ref,menu,y):
    all_prices = policy.price(s,st,0,menu,ref)
    k = policy.repair['rollouts']
    if not 3<=k<100:
        raise ValueError('Invalid path budget')
    with torch.no_grad():
        if not menu['legal'].all():
            raise AssertionError('The first menu must be complete')
        score = (all_prices['one_gain']*ref['priority']).sum(-1)
        score2 = (all_prices['gain']*ref['priority']).sum(-1)-policy.opt['cost_per_read']*all_prices['more'].sigmoid()
        best = score.argmax(1,keepdim=True)
        other = score2.scatter(1,best,-torch.inf).argmax(1,keepdim=True)
        anchors = torch.cat((best,other),1)
        random = torch.rand_like(score).scatter(1,anchors,-1.).topk(k-2,dim=1).indices
        ids = torch.cat((anchors,random),1)
        ins = choose(menu,ids)
        ins['permission'] = take(all_prices['grant'],ids)
        prob = torch.ones_like(ids,dtype=torch.float)
        prob[:,2:] = (k-2)/98.
        base = (st['p']>=s['tau']).float()
        roll = []
        for j in range(k):
            pick = {a:v[:,j:j+1] for a,v in ins.items()}
            final,plan,first,second,pre = replay_future(policy,s,st,ref,pick,pick['legal'][:,0])
            def bits(state):
                return (state['p']>=s['tau']).float()-base
            now,pre_bits,last = bits(first['after']),bits(plan),bits(final)
            changed = path_changes(now,pre_bits,last)
            if not policy.taskwise:
                changed = changed.any(-1)
            roll.append(dict(immediate=utility(now,y,ref),preplanned=utility(pre_bits,y,ref),
                terminal=utility(last,y,ref),feedback=utility(last-pre_bits,y,ref),
                approved=first['decision']['approved'][:,0],first_delta=now,delta=last,changed_path=changed,
                paid=final['spent'],next=second['ins']['index'][:,0],planned=pre['ins']['index'][:,0],
                proposal=first['obs']['proposal'][:,0],undo=second['decision']['undo'][:,0]))
        events = {k:torch.stack([r[k] for r in roll],1) for k in roll[0]}
        more = events['paid']>1
        target = torch.stack((events['preplanned']-events['immediate'],events['feedback']),-2)
        if not torch.allclose(target.sum(-2)+events['immediate'],events['terminal'],atol=1.e-5,rtol=1.e-5):
            raise ArithmeticError('Feedback counted twice')
        # Half on highest-value candidates and half on the unbiased full-menu mean.
        weights = .5/(100*prob)
        weights[:,:2] += .25
    price = {k:take(all_prices[k],ids) for k in ('more','gain','event_logits','unit','plan','feedback','one_gain')}
    changed = events['changed_path']
    paid_loss = masked_mean(F.binary_cross_entropy_with_logits(price['more'],more.float(),reduction='none'),weights)
    if policy.taskwise:
        event_mask = (weights*more)[...,None,None]
        value_mask = changed.repeat_interleave(2,-1)
        if (target.masked_select(~value_mask).abs()>1.e-6).any():
            raise AssertionError('Credit assigned across unrelated tasks')
        fb_change = changed[...,1,:].any(-1)
    else:
        event_mask = (weights*more)[...,None]
        value_mask = changed[...,None]
        fb_change = changed[...,1]
    event_loss = masked_mean(F.binary_cross_entropy_with_logits(price['event_logits'],changed.float(),reduction='none'),
                             event_mask)
    value_loss = masked_mean((price['unit']-target).square(),weights[...,None,None]*value_mask)
    loss = paid_loss+event_loss+value_loss
    events.update(index=ids,prob=prob,permission=ins['permission'],centers=ins['centers'],sites=ins['sites'],legal=ins['legal'],
                  risk=all_prices['p'][:,0],prediction=price['gain'],pred_feedback=price['feedback'],
                  predicted_advance=price['plan'],one_gain=price['one_gain'],importance=weights)
    bits = events['delta']!=0
    return loss,dict(cost=paid_loss,events=event_loss,value=value_loss,changed=bits.sum(),paid=events['paid'].sum(),
                     feedback_changes=fb_change.sum(),act_changed=bits[...,:4].sum(),exp_changed=bits[...,4:].sum()),events


def stage_loss(policy,s,ref,t,stage,y,source,turn,offsets=None):
    st,history = prefix_state(policy,s,ref) if t else (start(s),{})
    menu = policy.menu(s,st,t)
    common = dict(**history,spent=st['spent'],history=st['h'],margin=margin(s,st))
    if 'reserve' in st:
        common['first_held'] = st['reserve']
    if stage=='route' and t==0:
        loss,info,events = continuation_loss(policy,s,st,ref,menu,y)
        return loss,info,dict(**common,**events)
    legal = menu['legal']
    obs = policy.observe(s,st,t,menu,legal)
    if policy.reserve and t:
        standalone = obs['standalone']
        def flipped(delta):
            return ((st['z'][:,None]+delta).sigmoid()>=s['tau'])!=(st['p']>=s['tau'])[:,None]
        common.update(standalone=standalone,used_credit=obs['used_credit'],
                      extra_cross=flipped(obs['proposal'])&~flipped(standalone)&(obs['used_credit']!=0))
    common.update(prob=legal.float(),index=menu['index'],centers=menu['centers'],sites=menu['sites'],legal=legal,
                  permission=menu['permission'],proposal=obs['proposal'],e_rms=obs['e'].square().mean(-1).sqrt(),
                  sigma=obs['sigma'].mean(-1))
    use = menu['permission']&legal[...,None]
    events = {}
    if policy.repair.get('residual') and stage in ('predict','realign','proposal','write'):
        from fate_oia.engine import ci26_residual
        if stage in ('predict','realign'):
            loss,info = ci26_residual.predict_contrast(menu,obs)
        else:
            loss,info = ci26_residual.proposal_loss(policy,s,st,t,menu,obs,y,source,offsets,turn,stage=='write')
    elif stage=='predict':
        err = obs['values'].detach()-obs['mu']
        sigma = obs['sigma']
        dims = valid_channels(menu['op'],sigma.size(-1))
        mask = dims&legal[...,None]
        mse = masked_mean(err.square().mean(2),mask)
        residual = (err[:,:,0]-err[:,:,1]).detach()
        nll = masked_mean(.5*(residual/sigma).square()+sigma.log(),mask)
        loss,info = mse+nll,dict(mse=mse,nll=nll)
    elif stage=='proposal':
        loss,info = proposal_loss(policy,s,st,t,menu,obs,y,source,use)
    elif stage=='approval':
        loss,info,events = approve_loss(policy,s,st,t,menu,obs,y,use)
    elif stage in ('route','warm'):
        loss,info,events = immediate_loss(policy,s,st,t,ref,menu,obs,y)
    else:
        raise ValueError(stage)
    return loss,info,dict(**common,**events)
