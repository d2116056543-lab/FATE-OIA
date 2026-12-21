"""Stage-local supervision. No target is an argument to a policy action."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from fate_oia.models.ci26_policy import choose, start, utility, margin, take


ORDER = ((0,'predict'),(0,'proposal'),(0,'approval'),(1,'predict'),(1,'proposal'),
         (1,'approval'),(1,'route'),(0,'route'))


def activate(policy,t,name):
    policy.eval().requires_grad_(False)
    policy.zero_grad(set_to_none=True)
    part = getattr(policy.steps[t],name)
    part.train().requires_grad_(True)
    if name=='route' and t==1:
        part.feedback.requires_grad_(False)
        part.continue_cost.requires_grad_(False)
        part.immediate.requires_grad_(False)
    return [v for v in part.parameters() if v.requires_grad]


def sample(menu, all_questions, turn=0, alternatives=2, stratify=False):
    # One main draw and up to two ordered alternatives without replacement per question.
    legal = menu['legal'].reshape(len(menu['legal']),25,4)
    n = len(legal)
    device = legal.device
    q = torch.arange(25,device=device).expand(n,-1)
    mass = torch.ones(n,25,device=device)
    if stratify:
        # Two questions out of the six closest margins, two out of the other nineteen.
        ordered = menu['margin'][:,::4].abs().argsort(1)
        def draw(ids):
            return take(ids,torch.rand_like(ids.float()).argsort(1)[:,:2])
        q = torch.cat((draw(ordered[:,:6]),draw(ordered[:,6:])),1)
        mass = torch.tensor([2/6,2/6,2/19,2/19],device=device).expand(n,-1)
    elif not all_questions:
        q = (torch.randint(25,(n,1),device=device)+turn)%25
        mass = torch.full_like(q,1/25,dtype=torch.float)
    allowed = take(legal,q)
    probs = allowed.float()/allowed.sum(-1,keepdim=True).clamp_min(1)
    order = torch.rand_like(probs).masked_fill(~allowed,2).argsort(-1)[...,:alternatives+1]
    chosen = (4*q[...,None]+order).flatten(1)
    ins = choose(menu,chosen)
    num = allowed.sum(-1,keepdim=True)
    prob = (num-torch.arange(alternatives+1,device=device)).clamp_min(1).float().reciprocal()
    prob = prob * allowed.gather(-1,order)
    prob[...,0] *= mass
    return ins,prob.flatten(1),order


def paired_loss(d,inst,y,initial,dist,source,radius):
    # Fixed candidate priority, not draw order. Uniform subsets keep all alternatives accountable.
    n = len(y)
    k = d.shape[1]//25
    code = inst['index'].reshape(n,25,k)%4
    chosen = inst['question']
    shift = d.gather(-1,chosen[...,None]).squeeze(-1).reshape(n,25,k)
    score = shift.new_zeros(n,25,4).scatter(2,code,shift)
    valid = torch.zeros_like(score,dtype=torch.bool).scatter(2,code,inst['legal'].view(n,25,k))
    permissions = torch.zeros(n,25,4,25,device=d.device,dtype=torch.bool).scatter(
        2,code[...,None].expand(-1,-1,-1,25),inst['permission'].reshape(n,25,k,25))
    pair = (dist[:,None]-dist[None,:]).abs()
    can = (initial[:,None]==initial[None,:]) & (y[:,None]!=y[None,:]) & (source[:,None]!=source[None,:])[:,:,None]
    wrong = y.bool()!=initial
    numerator = d.sum()*0
    counts, wins, signs, repeats = 0,0,0,0
    delta_values = []
    for a,b in ((0,2),(1,3),(0,1),(2,3)):
        present = valid[:,:,a]&valid[:,:,b]&(permissions[:,:,a]==permissions[:,:,b]).all(-1)
        # A fixed role order prevents random swapping from cancelling the learning signal.
        feasible = can & present[:,None] & present[None,:] & wrong[:,None] & (pair<=radius)
        closest = pair.masked_fill(~feasible,torch.inf).argmin(1)
        use = feasible.any(1)
        v = (1-2*initial.float())*(score[:,:,a]-score[:,:,b])
        delta = v-v.gather(0,closest)
        multiplicity = torch.zeros_like(v).scatter_add(0,closest,use.float())
        scale = use.float()/multiplicity.gather(0,closest).clamp_min(1)
        for side in (True,False):
            weights = scale*(initial==side)
            per_class = weights.sum(0)
            loss = (weights*F.softplus(-delta)).sum(0)/per_class.clamp_min(1)
            numerator = numerator + loss.sum()
            counts = counts + (per_class>0).sum()
        wins = wins + ((delta>0)&use).sum()
        signs = signs + ((v.sign()>v.sign().gather(0,closest))&use).sum()
        repeats = repeats + (multiplicity-1).clamp_min(0).sum()
        delta_values.append(delta[use].detach())
    values = torch.cat(delta_values)
    return numerator/counts.clamp_min(1), dict(pairs=values.numel(),wins=wins,sign_wins=signs,reused=repeats,
                          possible=wrong.sum()*4,delta_abs=values.abs().sum())


def masked_mean(x,mask):
    return (x*mask).sum()/mask.expand_as(x).sum().clamp_min(1)


@torch.no_grad()
def explore_a(policy,s,ref,turn):
    st = start(s)
    menu = policy.menu(s,st,0)
    ins,prob,_ = sample(menu,False,turn,0)
    result,receipt = policy.perform(s,st,0,ins,ins['legal'][:,0],ref)
    return result,dict(first=ins['index'],first_prob=prob,first_proposal=receipt['obs']['proposal'],
                       first_approved=receipt['decision']['approved'],first_centers=ins['centers'])


@torch.no_grad()
def replay_future(policy,s,st,ref,ins,active):
    # The B plan sees only the intended A address, not its observations or subsequent approvals.
    plan = dict(st,spent=active.long(),used=ins['centers'][:,0],op=ins['op'][:,0])
    pre,_,_ = policy.select(s,plan,1,ref,force=active)
    now,first = policy.perform(s,st,0,ins,active,ref)
    after,go,_ = policy.select(s,now,1,ref)
    end,second = policy.perform(s,now,1,after,go,ref)
    from fate_oia.models.ci26_reserve import control_state
    no_feedback = control_state(now,'preplanned')
    pre = policy.rebind(s,no_feedback,1,pre)
    alternative,pre_record = policy.perform(s,no_feedback,1,pre,go,ref,mode='preplanned')
    return end,alternative,first,second,pre_record


def route_loss(policy,s,st,t,ref,menu,y,turn):
    ins,prob,_ = sample(menu,False,turn,stratify=True)
    price = policy.price(s,st,t,ins,ref)
    valid = ins['legal']
    actual = []
    with torch.no_grad():
        for j in range(valid.size(1)):
            row = {k:v[:,j:j+1] for k,v in ins.items()}
            if t==0:
                end,pre,first,second,other = replay_future(policy,s,st,ref,row,valid[:,j])
            else:
                end,first = policy.perform(s,st,t,row,valid[:,j],ref)
                pre,second,other = end,first,first
            prop = first['obs']['proposal'][:,0]
            crossing = (((st['z']+prop).sigmoid()>=s['tau'])!=(st['p']>=s['tau']))&(prop!=0)
            supported = first['decision']['risk_support']
            approved = first['decision']['approved'][:,0]
            actual.append(dict(p=end['p'],paid=end['spent']-st['spent'],pre=pre['p'],crossing=crossing,
                unsupported=crossing&~supported,rejected_risk=crossing&supported&~approved,
                posterior=first['decision']['pi'][:,0],
                immediate=first['after']['p'],next=second['ins']['index'][:,0],
                planned=other['ins']['index'][:,0],proposal=first['obs']['proposal'][:,0],
                approved=first['decision']['approved'][:,0],undo=first['decision']['undo'][:,0]))
        records = {k:torch.stack([r[k] for r in actual],1) for k in actual[0]}
        stop = (st['p']>=s['tau'])[:,None].float()
        lived = (records['p']>=s['tau']).float()
        delta = lived-stop
        pre = (records['pre']>=s['tau']).float()
        label = y[:,None].expand_as(delta)
        terminal = utility(delta,label,ref)
        feedback = utility(lived-pre,label,ref)
        mask = valid[...,None]&price['reachable']
        if ((delta!=0)&~mask&valid[...,None]).any():
            raise AssertionError('Price omitted an achievable write or rollback')
        inclusion = delta.new_tensor([2/6,2/6,2/19,2/19]).repeat_interleave(3)
        weights = 1/(25*inclusion)
        mask = mask.float()*weights[None,:,None]
    chosen_g = price['g'].gather(-1,label.long()[...,None]).squeeze(-1)
    bce = masked_mean(F.binary_cross_entropy(chosen_g,delta.abs(),reduction='none'),mask)
    one_bce = 0.
    if t==0:
        change = ((records['immediate']>=s['tau'])!=stop.bool()).float()
        one = price['once'].gather(-1,label.long()[...,None]).squeeze(-1)
        one_mask = (price['direct']&valid[...,None]).float()*weights[None,:,None]
        one_bce = masked_mean(F.binary_cross_entropy(one,change,reduction='none'),one_mask)
    residual = price['gain']-terminal
    paid = records['paid'].reshape(len(y),4,3)
    legal = valid.reshape(len(y),4,3)
    equal = (paid[:,:,1:]==paid[:,:,:1]) & legal[:,:,1:] & legal[:,:,:1]
    residual = residual.reshape(len(y),4,3,4)
    contrast = masked_mean((residual[:,:,1:]-residual[:,:,:1]).square(),equal[...,None]*weights[None,::3,None,None])
    feedback_loss = masked_mean((price['feedback']-feedback).square(),(valid*weights)[...,None]) if not t else 0.
    more_loss = masked_mean(F.binary_cross_entropy_with_logits(price['more'],(records['paid']>1).float(),
                            reduction='none'),valid*weights) if not t else 0.
    return bce+one_bce+contrast+feedback_loss+more_loss, dict(bce=bce,one=one_bce,contrast=contrast,feedback=feedback_loss,cost=more_loss,
        changed=delta.abs().sum(),reachable=(mask>0).sum(),paid=records['paid'].sum()), dict(**records,prob=prob,index=ins['index'],
        inclusion=inclusion.expand_as(valid),permission=ins['permission'],reachable=price['reachable'],
        g=price['g'],risk=price['p'][:,0],
        centers=ins['centers'],legal=valid,terminal=terminal,feedback=feedback,prediction=price['gain'],
        quantity=price['quantity'],selective=price['selective'],unchanged=delta==0,stop=stop)


def stage_loss(policy,s,ref,t,stage,y,source,turn):
    if t:
        st,history = explore_a(policy,s,ref,turn)
    else:
        st,history = start(s),{}
    step = policy.steps[t]
    menu = policy.menu(s,st,t)
    context = dict(**history,menu=menu['centers'],available=menu['legal'],spent=st['spent'],
                   margin=margin(s,st),history=st['h'])
    if stage=='route':
        loss,info,events = route_loss(policy,s,st,t,ref,menu,y,turn)
        return loss,info,dict(**context,**events)
    ins,prob,_ = sample(menu,True,turn)
    legal = ins['legal']
    obs = policy.observe(s,st,t,ins,legal)
    log = dict(**context,prob=prob,index=ins['index'],centers=ins['centers'],legal=legal,
               permission=ins['permission'],proposal=obs['proposal'],
               e_rms=obs['e'].square().mean(-1).sqrt(),sigma=obs['sigma'].mean(-1))
    if stage=='predict':
        err = obs['values'].detach()-obs['mu']
        sigma = obs['sigma']
        residual = (err[:,:,0]-err[:,:,1]).detach()
        # Padding is structural, not an observed zero-variance dimension.
        dims = (torch.arange(sigma.size(-1),device=sigma.device)<160) | ins['op'].bool()[...,None]
        use = legal[...,None]&dims
        mse = masked_mean(err.square().mean(2),use)
        nll = masked_mean(.5*(residual/sigma).square()+sigma.log(),use)
        return mse+nll,dict(mse=mse,nll=nll,scale=sigma.mean()),log
    use = ins['permission'] & legal[...,None]
    target = y[:,None].expand_as(use)
    if stage=='proposal':
        score = st['z'][:,None]+obs['proposal']
        bce = masked_mean(F.binary_cross_entropy_with_logits(score,target,reduction='none'),use)
        # A paired challenge only grants the focal bit on both arms. The writer is separable per bit.
        focal = F.one_hot(ins['question'],25).bool()
        compare,info = paired_loss(obs['proposal']*focal,dict(ins,permission=focal),y,s['p0']>=s['tau'],margin(s,start(s)),source,
                                   policy.opt['margin_radius'])
        pseudo,_ = step.proposal.state_only(ins)
        state_loss = masked_mean(F.binary_cross_entropy_with_logits(st['z'][:,None]+pseudo,target,reduction='none'),use)
        return bce+state_loss+policy.opt['contrast_weight']*compare,dict(bce=bce,state_only=state_loss,contrast=compare,**info),log
    if stage!='approval':
        raise ValueError(stage)
    risk = step.approval
    use = use | ((st['z']!=st['z0'])[:,None]&legal[...,None])
    pre = risk.before(s,st)
    post = risk.after(s,st,ins,obs)
    proper_pre = F.binary_cross_entropy_with_logits(pre,y)
    proper_post = masked_mean(F.binary_cross_entropy_with_logits(post,target,reduction='none'),use)
    # Count each distinct training prefix once per direction and truth value outside the optimization graph.
    log.update(pre=pre.sigmoid(),post=post.sigmoid(),direction=(st['p']>=s['tau']),
               crossing=(((st['z'][:,None]+obs['proposal']).sigmoid()>=s['tau'])!=(st['p']>=s['tau'])[:,None]) & use)
    shadow = policy.observe(s,st,t,ins,legal,'state_only')
    shadow_post = risk.shadow.after(s,st,ins,shadow)
    control = masked_mean(F.binary_cross_entropy_with_logits(shadow_post,target,reduction='none'),use)
    control = control+F.binary_cross_entropy_with_logits(risk.shadow.before(s,st),y)
    return proper_pre+proper_post+control,dict(pre=proper_pre,post=proper_post,shadow=control,exposed=use.sum()),log
