"""Reader-only repair. The v8 checkpoint format and its policy are not modified."""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F

from .ci26_policy import (ActivePolicy, Proposal, Nominate, choose, expand, take, mlp,
                          margin, gain_terms, utility, reduce_gain, innovation, rank)
from .ci26_scene import WIDTH, KEYS, DETAIL, HIST, refine
from .ci26_semantics import bind_reader, orient
from .ci26_reserve import available, corroborate, weak


def valid_channels(op,width,mode='live'):
    c = torch.arange(width,device=op.device)
    if mode in ('mean','old_points'):
        return (c<DETAIL).expand(*op.shape,width)
    use = torch.where(op[...,None].bool(),c<DETAIL,(c<160)|(c>=DETAIL))
    return use & (c<DETAIL) if mode=='compressed' else use


def build_policy(names, cfg, opt):
    if 'repair' not in opt:
        return ActivePolicy(names, cfg, opt)
    if opt['repair']['version'] != 9:
        raise ValueError('Unknown reader version')
    return ConditionalReader(names, cfg, opt)


def task_contract(gain):
    parts = gain.unflatten(-1, (2,2))
    ok = (parts[...,0]>0) & (parts[...,1]>=0)
    mask = torch.cat((ok[...,:1].expand(*ok.shape[:-1],4), ok[...,1:].expand(*ok.shape[:-1],21)), -1)
    return (parts*ok[...,None]).flatten(-2), mask


def continuation_terms(control, reachable):
    # Distinct event probabilities for plan/feedback and action/reason. A reason-only event
    # must not train an action value, nor can a formally unreachable task earn credit.
    more = control[...,0]-1.
    event_logits = control[...,1:5].unflatten(-1,(2,2))-control.new_tensor([[2.,2.],[3.,3.]])
    unit = control[...,5:].unflatten(-1,(2,4))
    chance = event_logits.sigmoid()*reachable[...,None,:]
    expected = more.sigmoid()[...,None,None]*chance.repeat_interleave(2,-1)*unit
    plan,feedback = expected.unbind(-2)
    return more,event_logits,unit,plan,feedback


class SceneRisk(nn.Module):
    """Continuous class posterior, with a true zero-evidence nested post-read model."""
    def __init__(self, neutral=False):
        super().__init__()
        self.neutral = neutral
        self.register_buffer('support', torch.zeros(25,2,2,dtype=torch.long))
        self.offset = nn.Parameter(torch.tensor([0.]*4+[-1.5]*21))
        self.slope = nn.Parameter(torch.zeros(25))
        self.state = nn.Linear(25,25,bias=False)
        self.node = nn.Parameter(torch.zeros(25,384))
        self.history = nn.Linear(HIST,25,bias=False)
        self.update = nn.Linear(WIDTH,25,bias=False)
        self.strength = nn.Parameter(torch.zeros(25))
        nn.init.zeros_(self.state.weight)
        nn.init.zeros_(self.update.weight)

    def before(self,s,st):
        z = st['z'].clamp(-10,10)
        x = F.layer_norm(s['nodes'],(384,))
        residual = self.state(z.tanh())+(x*self.node).sum(-1)+self.history(st['h'])
        return self.offset + z*torch.exp(self.slope.clamp(-1.5,1.5)) + 2*(residual/2).tanh()

    def after(self,s,st,ins,obs):
        prior = self.before(s,st).detach()[:,None]
        trust = self.strength.tanh() if self.neutral else F.softplus(self.strength)
        post = self.update(obs['content']) + obs['proposal']*trust
        return prior + 2*(post/2).tanh()*ins['permission']


class ContextNomination(Nominate):
    def __init__(self, use_map=False):
        super().__init__()
        self.use_map = use_map
        self.aligned = False
        self.scene_key = nn.Linear(KEYS, WIDTH, bias=False)
        self.context = nn.Linear(25,WIDTH,bias=False)

    def forward(self,reader,s,state,mode='live',fixed=None):
        keys,common,diff = reader.keys(s,mode)
        n = len(keys)
        device = keys.device
        dist = margin(s,state)
        left = (2-state['spent']).float()[:,None].expand_as(dist)
        situation = torch.stack((dist.clamp(-8,8),dist.tanh(),left),-1)
        q = self.norm(self.identity.weight + self.node(s['nodes']) + self.situation(situation)
                      + self.history(state['h'])[:,None] + self.context(dist.tanh())[:,None])
        qn = F.normalize(q,dim=-1)
        scores = qn @ qn.transpose(1,2) - .35*dist.abs()[:,None,:]
        partner = scores.masked_fill(~reader.links,-torch.inf).argmax(-1)
        label = torch.arange(25,device=device).expand(n,-1)
        action = torch.where(label<4,label,partner).clamp_max(3)
        geom = orient(reader,common+take(diff,action))
        predicate = torch.einsum('jsp,bpk->bjsk',reader.priors,s['prior'])
        predicate = predicate/reader.priors.sum(-1).clamp_min(1)[None,:,:,None]
        def relative(x):
            return ((x+1.e-4).log()-(x.mean(-1,keepdim=True)+1.e-4).log()).clamp(-4,4)
        poles = self.poles(q).reshape(n,25,2,WIDTH)
        visual = torch.einsum('bjpd,bkd->bjpk',poles,self.key(keys[:,:,:16])) / math.sqrt(WIDTH)
        common_key = torch.einsum('bjpd,bkd->bjpk',poles,self.scene_key(keys)) / math.sqrt(WIDTH)
        hint = (relative(predicate)+relative(geom.clamp_min(0)))*.5
        label_guidance = self.use_map and mode not in ('no_label_prior','no_explicit_hint')
        if label_guidance:
            focused = s['label_map']
            attention = s['label_attention']
            if mode=='wrong_label_prior':
                focused = focused.roll(1,1)
                attention = attention.roll(1,1)
        if mode=='no_explicit_hint':
            hint = torch.zeros_like(hint)
        guided = visual + common_key + self.rho(q).sigmoid()[...,None]*hint
        if self.aligned and label_guidance:
            # A prior is a vote in the ranked field, never a post-ranking overwrite.
            focus = focused.log1p().clamp_max(4.)
            guided = guided + torch.stack((focus, -.25*focus),2)
        # An observed pole cannot also serve as its own counter-region.
        grid = torch.arange(144,device=device)
        used = (grid[None,:,None]==state['used'][:,None]).any(-1)
        score = torch.stack((guided,visual),2)-used[:,None,None,None,:].float()*1.5
        a = score[:,:,0,0].argmax(-1)
        b = score[:,:,1,0].masked_fill(grid==a[...,None],-torch.inf).argmax(-1)
        plus = torch.stack((a,b),2)
        minus = score[:,:,:,1].masked_fill(grid==plus[...,None],-torch.inf).argmax(-1)
        centers = torch.stack((plus,minus),-1).repeat_interleave(2,2).reshape(n,-1,2)
        j = label.repeat_interleave(4,1)
        code = torch.arange(100,device=device).expand_as(j)
        op = code%2
        link = take(partner,j).masked_fill(code%4>=2,-1)
        # One action alternative uses the label peak, not all roles or the reason-private branch.
        if label_guidance and not self.aligned:
            primary = focused[:,:4].masked_fill(used[:,None],-1.).argmax(-1)
            prev = centers[:,:16:4]
            secondary = torch.where(prev[...,1]==primary,prev[...,0],prev[...,1])
            centers[:,:16:4] = torch.stack((primary,secondary),-1)
        if fixed is not None:
            at = fixed['index']
            centers = centers.scatter(1,at[...,None].expand(-1,-1,2),fixed['centers'])
            op = op.scatter(1,at,fixed['op'])
            link = link.scatter(1,at,fixed['partner'])
        sites = reader.center[centers]
        if label_guidance and mode!='block_center':
            if self.aligned:
                sites = refine(attention,centers.reshape(n,25,8),reader).reshape_as(centers)
            else:
                sites[:,:16:4] = refine(attention[:,:4],centers[:,:16:4],reader)
        if fixed is not None and 'sites' in fixed:
            at = fixed['index']
            old = fixed['sites']
            same = (old//80//5*16+old%80//5)==fixed['centers']
            locked = torch.where(same,old,take(sites,at))
            sites = sites.scatter(1,at[...,None].expand_as(locked),locked)
        score_map = score.flatten(1,2).repeat_interleave(2,1)
        addr = score_map.gather(-1,centers[...,None]).squeeze(-1)
        logprob = score_map.log_softmax(-1).gather(-1,centers[...,None]).squeeze(-1)
        overlap = (centers[...,None]==state['used'][:,None,None]).any(-1).sum(-1)
        legal = ((overlap<2)|(op!=state['op'][:,None])) & (state['spent'][:,None]<2)
        permission = F.one_hot(j,25).bool() | ((link>=0)[...,None]&F.one_hot(link.clamp_min(0),25).bool())
        key,query = take(keys,centers),take(q,j)
        pair = torch.cat((key.mean(2),(key[:,:,0]-key[:,:,1]).abs(),addr.mean(2,keepdim=True),
                         (addr[:,:,0]-addr[:,:,1]).abs()[...,None],op[...,None].float(),overlap[...,None].float()),-1)
        u = self.pre(query)*self.interact(pair)+self.history(state['h'])[:,None]
        return dict(index=code,question=j,partner=link,centers=centers,sites=sites,score=addr,op=op,legal=legal,
                    permission=permission,key=key,query=query,interaction=u,overlap=overlap,
                    margin=take(dist,j),remaining=take(left,j),source=take(action,j),address_logp=logprob)


class ContrastWriter(Proposal):
    def __init__(self,beta,use_map=False):
        super().__init__(beta)
        self.nominate = ContextNomination(use_map)
        self.norm = nn.LayerNorm(WIDTH,elementwise_affine=False)
        self.detail_weight = nn.Parameter(torch.zeros(25))

    def factors(self,e,ins):
        x = torch.cat((ins['query'],ins['interaction']),-1)
        context = self.norm(self.mix(x))
        c = self.content(e)
        gate = self.gate(torch.cat((self.amplitude(e.abs()),context),-1))
        signal = self.write(c*(1+context.tanh())) * (1+self.detail_weight.tanh())
        return gate,signal,c

    def forward(self,e,ins):
        gate,signal,c = self.factors(e,ins)
        return ins['permission']*self.beta*gate.sigmoid()*signal.tanh(), c


class HurdleRoute(nn.Module):
    """Estimate reach and acceptance separately, including correct-but-vulnerable examples."""
    def __init__(self,first,taskwise=False):
        super().__init__()
        self.taskwise = taskwise
        self.context = nn.Sequential(nn.Linear(2*WIDTH+5,64), nn.SiLU())
        self.label = nn.Embedding(25,16)
        self.key = nn.Linear(64,16)
        self.events = mlp(16+8,6,32)
        self.register_buffer('scale_sum',torch.zeros(25))
        self.register_buffer('scale_count',torch.zeros(25))
        if first:
            self.navigation = mlp(64+4+(50 if taskwise else 0),13 if taskwise else 11,48)
            nn.init.zeros_(self.navigation[-1].weight)
            nn.init.zeros_(self.navigation[-1].bias)

    def forward(self,ins,dist,side,pi,edited,scale,credit=None):
        x = torch.cat((ins['query'],ins['interaction'],ins['margin'][...,None].tanh(),
            ins['margin'][...,None].abs().clamp_max(3),ins['op'][...,None].float(),
            ins['overlap'][...,None].float(),ins['remaining'][...,None]),-1)
        h = self.context(x)
        ratio = (dist.abs()/scale).clamp_max(12.)
        extra = torch.stack((dist.tanh(),side.float(),pi,edited.float(),ratio/4.,
                             scale.expand_as(dist),dist.abs().clamp_max(3)),-1)
        joint = self.key(h)[:,:,None]*self.label.weight
        out = self.events(torch.cat((joint,expand(extra,h.size(1)),ins['permission'][...,None].float()),-1))
        reach,allow,challenge = out.chunk(3,-1)
        if self.taskwise:
            reach = reach + challenge
        # A Laplace reference envelope is a trainable offset, not a hard eligibility rule.
        gap = torch.where(edited,torch.zeros_like(ratio),ratio)[:,None]
        if credit is not None:
            # A second purchase can cover the remaining distance only on a fresh support.
            smaller = ((dist[:,None]+credit).abs()/scale).clamp_max(12.)
            gap = torch.where((credit*dist[:,None]<0)&~edited[:,None],smaller,gap)
        reach = reach - gap[...,None]
        return h,reach,allow,challenge


class ConditionalReader(ActivePolicy):
    def __init__(self,names,cfg,opt):
        super().__init__(names,cfg,opt)
        self.repair = opt['repair']
        if self.repair.get('semantic_arm'):
            bind_reader(self.reader,self.repair['semantic_arm'])
        self.taskwise = self.repair.get('taskwise',False)
        self.reserve = self.repair.get('reserve',False)
        self.reader.wide = self.repair.get('full_layer',False)
        for t,step in enumerate(self.steps):
            step.proposal = ContrastWriter(opt['beta'],self.repair.get('label_prior',False))
            step.proposal.nominate.aligned = self.repair.get('aligned',False)
            if self.reader.wide:
                width = DETAIL+384
                for net in (step.predict.mean,step.predict.std):
                    net[-1] = nn.Linear(net[-1].in_features,width)
                step.proposal.content = nn.Linear(width,WIDTH,bias=False)
                step.proposal.amplitude = nn.Linear(width,WIDTH,bias=False)
            step.approval = SceneRisk(self.taskwise)
            step.approval.shadow = SceneRisk(self.taskwise)
            step.route = HurdleRoute(t==0,self.taskwise)
        self.register_buffer('navigation_ready',torch.tensor(False))

    def rebind(self,s,st,t,fixed,mode='live'):
        fresh = choose(self.steps[t].proposal.nominate(self.reader,s,st,mode,fixed),fixed['index'])
        if (fixed['permission'] & ~fresh['permission']).any():
            raise AssertionError('Rebinding escalated write authority')
        return dict(fresh,permission=fixed['permission'])

    def observe(self,s,st,t,ins,active,mode='live',values=None):
        if mode=='state_only' and not self.reader.wide:
            return super().observe(s,st,t,ins,active,mode,values)
        step = self.steps[t]
        mu,sigma = step.predict(ins,st)
        if mode=='state_only':
            values = torch.zeros_like(mu)
        elif values is None:
            values = self.reader.purchase(s,ins['centers'],ins['op'],active,mode,ins['sites'])
        mask = valid_channels(ins['op'],values.size(-1),mode)
        scale = sigma.detach()
        nu = innovation(values,mu.detach(),scale,'no_anchor',mask)
        contrast = innovation(values,mu.detach(),scale,'unconditional',mask)
        # A stopped row has a zero contrast. Use a zero subgradient rather than
        # differentiating sqrt(0) now that purchased values can require gradients.
        power = contrast.square().sum(-1,keepdim=True)/mask.sum(-1,keepdim=True)
        rms = power.clamp_min(1.e-20).sqrt().masked_fill(power==0,0) if self.repair.get('aligned') else power.sqrt()
        e = nu*rms/(rms+self.repair['anchor_floor'])
        if mode in ('no_content','unconditional','no_anchor'):
            e = innovation(values,mu.detach(),scale,mode,mask)
        e = e*active[...,None]
        if mode=='state_only':
            d,content = step.proposal.state_only(ins)
            d = d*active[...,None]
            e = torch.zeros_like(e)
        else:
            d,content = step.proposal(e,ins)
        d = d.masked_fill(((s['p0']==0)|(s['p0']==1))[:,None],0)
        row = dict(values=values,mu=mu,sigma=sigma,e=e,proposal=d,content=content,active=active)
        if self.reserve:
            side = (st['p']>=s['tau']).long()
            ix = torch.arange(25,device=side.device)
            support = step.approval.support[ix,side].amin(-1)>=self.opt['min_support']
            can_hold = mode not in ('state_only','no_content','no_reserve')
            keep = weak(s,st,ins,d,active,support) if can_hold and not t else torch.zeros_like(d)
            credit = available(st,ins) if can_hold and t and 'reserve' in st else torch.zeros_like(d)
            effective = corroborate(d,credit,step.proposal.beta)
            row.update(standalone=d,held=keep,credit=credit,proposal=effective,used_credit=effective-d)
        return row

    def advance(self,st,ins,obs,decision):
        out = super().advance(st,ins,dict(obs,e=obs['e'][...,:DETAIL]),decision)
        # Carry the actual task-trained content, not just the address or a random sketch.
        h = F.layer_norm(obs['content'][:,0],(WIDTH,)) + .25*ins['interaction'][:,0]
        out['h'] = torch.where(obs['active'][:,0,None],h.tanh(),st['h'])
        if self.reserve:
            # This is not a change to z or p. A rejected crossing is never deferred.
            out['reserve'] = obs['held'][:,0].detach()
        return out

    def price(self,s,st,t,ins,ref):
        step = self.steps[t]
        route = step.route
        side = st['p']>=s['tau']
        edited = side!=(s['p0']>=s['tau'])
        near = (margin(s,st).abs()<=step.proposal.beta+1.e-5)&(s['p0']>0)&(s['p0']<1)
        support = step.approval.support[torch.arange(25,device=side.device),side.long()].amin(-1)>=self.opt['min_support']
        accessible = ins['permission'] & (near&support)[:,None]
        rollback = edited & (support|~edited).all(-1,keepdim=True)
        direct = accessible | rollback[:,None]
        pi = step.approval.before(s,st).sigmoid()
        if self.repair.get('isolate_risk',False):
            # Price is allowed to consume a probability, not to train it as a routing code.
            pi = pi.detach()
        scale = ((route.scale_sum+.1)/(route.scale_count+1)).clamp(self.repair['min_scale'],self.repair['max_scale'])
        credit = available(st,ins) if self.reserve and t and 'reserve' in st else None
        h,cross,allow,soft = route(ins,margin(s,st),side,pi,edited,scale,credit)
        g = cross.sigmoid()*allow.sigmoid()*direct[...,None]
        rate,sel = gain_terms(side[:,None],pi[:,None],g)
        qty = utility(rate,pi[:,None],ref)
        spec = reduce_gain(sel,sel,ref)
        raw = qty+spec
        single,grant = task_contract(raw)
        # A rollback restores the complete prior, not an independently editable subset.
        has_edits = edited.any(1)[:,None,None]
        single = torch.where(has_edits,raw,single)
        grant = torch.where(has_edits,ins['permission'],grant & ins['permission'])
        tasks = torch.stack((grant[...,:4].any(-1),grant[...,4:].any(-1)),-1).repeat_interleave(2,-1)
        qty = torch.where(tasks|has_edits,qty,0.)
        spec = torch.where(tasks|has_edits,spec,0.)
        out = dict(p=pi[:,None],g=g,once=g,direct=direct,reachable=direct,grant=grant,raw=raw,
                   cross_logit=cross,accept_logit=allow,soft_logit=soft,scale=scale,quantity=qty,selective=spec,
                   one_quantity=qty,one_selective=spec,one_gain=single,gain=single,
                   feedback=torch.zeros_like(qty),more=torch.zeros_like(qty[...,0]))
        if not t:
            # Predict the preplanned continuation relative to A, and ONLY the advantage of feedback over it.
            nav_inputs = [h.detach(),single.detach()]
            if self.taskwise:
                ix = torch.arange(25,device=side.device)
                supported = self.steps[1].approval.support[ix,side.long()].amin(-1)>=self.opt['min_support']
                future = self.steps[1].route
                width = ((future.scale_sum+.1)/(future.scale_count+1)).clamp(self.repair['min_scale'],self.repair['max_scale'])
                envelope = torch.exp(-margin(s,st).abs()/width)*(near&supported)
                error = (pi-side.float()).abs()
                nav_inputs.append(expand(torch.cat((envelope,envelope*error),-1),h.size(1)).detach())
            control = route.navigation(torch.cat(nav_inputs,-1))
            if self.taskwise:
                reachable = (near&supported)[:,None] | grant
                tasks = torch.stack([reachable[...,:4].any(-1),reachable[...,4:].any(-1)],-1)
                more,event_logits,unit,plan,feedback = continuation_terms(control,tasks)
            else:
                more,plan_event,fb_event = control[...,:3].unbind(-1)
                more = more-1.
                event_logits = torch.stack((plan_event-2.,fb_event-3.),-1)
                unit = control[...,3:].view(*control.shape[:2],2,4)
                inc = more.sigmoid()[...,None,None]*event_logits.sigmoid()[...,None]*unit
                plan,feedback = inc.unbind(-2)
            out.update(more=more,plan=plan,feedback=feedback,event_logits=event_logits,unit=unit,
                       gain=single+plan+feedback)
        return out

    def select(self,s,st,t,ref,mode='live',force=None):
        menu = self.menu(s,st,t,mode)
        price = self.price(s,st,t,menu,ref)
        g = price['one_gain']
        cost = torch.full_like(g[...,0],self.opt['cost_per_read'])
        legal = menu['legal']
        short = torch.zeros_like(st['spent'],dtype=torch.bool)
        controls = ('static','fixed_stop','random_address','diverse','risk_only','sensitivity')
        if mode in controls:
            score = -menu['index'].float()
            if mode=='diverse':
                score = -menu['overlap'].float()+.01*menu['score'].sum(-1)
            elif mode=='risk_only':
                err = (price['p'][:,0]-(st['p']>=s['tau']).float()).abs()
                score = take(err,menu['question'])
            elif mode=='sensitivity':
                score = -menu['margin'].abs()+menu['score'].abs().sum(-1)
            elif mode=='random_address':
                score = ((menu['index']+17*t)*37%101).float()
            i = score.masked_fill(~legal,-torch.inf).argmax(1)
            act = ((take(g,i)*ref['priority']).sum(1)>take(cost,i)) & (take(g,i)>=0).all(-1)
        elif not t and mode!='myopic' and force is None and self.navigation_ready.item():
            extended = cost*(1+price['more'].sigmoid())
            n = g.shape[1]
            both = torch.cat((g,price['gain']),1)
            if self.repair.get('net_cost'):
                from fate_oia.engine.ci26_attribution import net_choice
                i,act = net_choice(both,legal.repeat(1,2),torch.cat((cost,extended),1),ref['priority'])
            else:
                i,act = rank(both,legal.repeat(1,2),torch.cat((cost,extended),1),ref['priority'])
            short = i<n
            i = i%n
            g = torch.where(short[:,None,None],g,price['gain'])
            cost = torch.where(short[:,None],cost,extended)
        else:
            i,act = rank(g,legal,cost,ref['priority'],force is not None)
        if force is not None:
            act = force & legal.any(1)
        if t:
            act = act & (st['spent']>0)
        chosen = choose(menu,i)
        planned = chosen['permission']
        chosen['permission'] = planned & take(price['grant'],i[:,None])
        continuing = act&~short if not t and force is None and self.navigation_ready.item() and mode not in (*controls,'myopic') else torch.zeros_like(act)
        return chosen,act,dict(predicted=take(g,i),expected_cost=take(cost,i),quantity=take(price['quantity'],i),
            selective=take(price['selective'],i),policy_feedback=take(price['feedback'],i)*continuing[:,None],commit_one=short&act,
            conditional_gain=price['gain'],one_gain=price['one_gain'],options=legal.sum(1),candidate_centers=menu['centers'],
            candidate_gain=g,candidate_legal=legal,pre_risk=price['p'][:,0],planned_permission=planned[:,0],
            step_plan=take(price['plan'],i)*continuing[:,None] if not t else torch.zeros_like(take(g,i)))
