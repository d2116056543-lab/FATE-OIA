"""Two-stage conditional-innovation policy. Labels only occur in the external loss code."""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F
from .ci26_scene import SceneReader, start, take, DETAIL, WIDTH, HIST, KEYS, NQ, OPTIONS


def mlp(d, n, width=64):
    return nn.Sequential(nn.Linear(d,width),nn.SiLU(),nn.Linear(width,n))


def choose(menu, index):
    if index.ndim == 1:
        index = index[:,None]
    return {k:take(v,index) for k,v in menu.items()}


def expand(x,m):
    return x[:,None].expand(-1,m,*x.shape[1:])


def features(x):
    return torch.stack((x,x.sign()),-1)


def margin(s,state):
    return state['z']-torch.logit(s['tau'].float())


def purchase_overlap(centers, used):
    return (centers.unsqueeze(-1)==used[:,None,None,:]).any(-1).sum(-1)


class Nominate(nn.Module):
    def __init__(self):
        super().__init__()
        self.identity = nn.Embedding(NQ,WIDTH)
        self.node = nn.Linear(384,WIDTH)
        self.situation = nn.Linear(3,WIDTH)
        self.history = nn.Linear(HIST,WIDTH,bias=False)
        self.norm = nn.LayerNorm(WIDTH)
        self.poles = nn.Linear(WIDTH,2*WIDTH)
        self.key = nn.Linear(16,WIDTH)
        self.rho = nn.Linear(WIDTH,2)
        self.interact = nn.Linear(KEYS*2+4,WIDTH)
        self.pre = nn.Linear(WIDTH,WIDTH)

    def forward(self, reader,s,state,mode='live',fixed=None):
        keys,common,diff = reader.keys(s,mode)
        n = len(keys)
        t = margin(s,state)
        remaining = (2-state['spent']).float()[:,None].expand_as(t)
        q = self.norm(self.identity.weight + self.node(s['nodes']) + self.history(state['h'])[:,None]
                      + self.situation(torch.cat((features(t),remaining[...,None]),-1)))
        visual = torch.einsum('bjpd,bkd->bjpk',self.poles(q).view(n,25,2,WIDTH),self.key(keys[:,:,:16]))/math.sqrt(WIDTH)
        # The paired label is declared before gathering values, never selected by a ground-truth label.
        link_score = F.normalize(q,dim=-1) @ F.normalize(q,dim=-1).transpose(1,2)
        link_score = link_score - t.abs()[:,None,:]*.2
        partner = link_score.masked_fill(~reader.links,-torch.inf).argmax(-1)
        identity = torch.arange(25,device=q.device).expand(n,-1)
        action = torch.where(identity<4,identity,partner).clamp_max(3)
        directed = common+take(diff,action)
        prior = torch.einsum('jsp,bpk->bjsk',reader.priors,s['prior'])
        prior = prior/reader.priors.sum(-1).clamp_min(1)[None,:,:,None]
        prior = prior + directed.clamp_min(0)
        rho = .25*self.rho(q).sigmoid().unsqueeze(-1)*(prior.amax(-1,keepdim=True)>0)
        guided = visual+rho*((prior+1.e-4).log()-(prior.mean(-1,keepdim=True)+1.e-4).log()).clamp(-4,4)
        used = (torch.arange(144,device=q.device)[None,:,None]==state['used'][:,None]).any(-1)
        score = torch.stack((guided,visual),2)-used[:,None,None,None,:].float()*1.5
        # One block representative per fixed 5x5 partition. Pure visual fallback never duplicates the first pole.
        grid = torch.arange(144,device=q.device)
        support0 = score[:,:,0,0].argmax(-1)
        support1 = score[:,:,1,0].masked_fill(grid==support0[...,None],-torch.inf).argmax(-1)
        plus = torch.stack((support0,support1),2)
        neg0 = score[:,:,0,1].masked_fill(grid==support0[...,None],-torch.inf).argmax(-1)
        neg1 = score[:,:,1,1].masked_fill((grid==support1[...,None])|(grid==neg0[...,None]),-torch.inf).argmax(-1)
        minus = torch.stack((neg0,neg1),2)
        pair = torch.stack((plus,minus),-1)
        # Scores of actually visited addresses remain in the graph; no derivative through argmax is assumed.
        centers = pair.repeat_interleave(2,2).reshape(n,-1,2)
        j = identity.repeat_interleave(OPTIONS,1)
        code = torch.arange(j.shape[1],device=q.device).expand_as(j)
        op, private = code%2, code%4>=2
        link = take(partner,j)
        link = torch.where(private,torch.full_like(link,-1),link)
        if fixed is not None:
            where = fixed['index']
            centers = centers.scatter(1,where[...,None].expand(-1,-1,2),fixed['centers'])
            op = op.scatter(1,where,fixed['op'])
            link = link.scatter(1,where,fixed['partner'])
        score_map = score.flatten(1,2).repeat_interleave(2,1)
        addr = score_map.gather(-1,centers[...,None]).squeeze(-1)
        overlap = purchase_overlap(centers,state['used'])
        legal = ((overlap<2)|(op!=state['op'][:,None])) & (state['spent'][:,None]<2)
        permission = F.one_hot(j,25).bool()|((link>=0)[...,None]&F.one_hot(link.clamp_min(0),25).bool())
        key = take(keys,centers)
        selected = take(q,j)
        key_input = torch.cat((key.mean(2),(key[:,:,0]-key[:,:,1]).abs(),addr.mean(2,keepdim=True),
                               (addr[:,:,0]-addr[:,:,1]).abs()[...,None],op[...,None].float(),overlap[...,None].float()),-1)
        u = self.pre(selected)*self.interact(key_input)+self.history(state['h'])[:,None]
        return dict(index=code,question=j,partner=link,centers=centers,score=addr,op=op,legal=legal,
                    permission=permission,key=key,query=selected,interaction=u,overlap=overlap,
                    margin=take(t,j),remaining=take(remaining,j),source=take(action,j))


class Predictor(nn.Module):
    def __init__(self,floor):
        super().__init__()
        self.mean = mlp(KEYS+HIST+1,DETAIL)
        self.std = mlp(KEYS*2+HIST+1,DETAIL)
        self.floor = floor

    def forward(self,instruction,state):
        x = instruction['key'].detach()
        condition = torch.cat((expand(state['h'].detach(),x.size(1)),instruction['op'][...,None].float()),-1)
        mu = self.mean(torch.cat((x,condition[:,:,None].expand(-1,-1,2,-1)),-1))
        pooled = torch.cat((x.mean(2),(x[:,:,0]-x[:,:,1]).abs(),condition),-1)
        return mu,F.softplus(self.std(pooled))+self.floor


def innovation(x, mu, sigma, mode='live', valid=None):
    c = (x[:,:,0]-x[:,:,1])/sigma
    nu = c-(mu[:,:,0]-mu[:,:,1])/sigma
    if valid is None:
        valid = torch.ones_like(c,dtype=torch.bool)
    c,nu = c.masked_fill(~valid,0),nu.masked_fill(~valid,0)
    r = (c.square().sum(-1,keepdim=True)/valid.sum(-1,keepdim=True).clamp_min(1)).sqrt()
    if mode == 'no_anchor':
        return nu
    if mode == 'unconditional':
        return c
    if mode == 'no_content':
        return torch.zeros_like(c)
    return (r/(1+r))*nu


class Writer(nn.Module):
    def __init__(self,beta):
        super().__init__()
        self.content = nn.Linear(DETAIL,WIDTH,bias=False)
        self.amplitude = nn.Linear(DETAIL,WIDTH,bias=False)
        self.mix = mlp(WIDTH*2,WIDTH)
        self.write = nn.Linear(WIDTH,25,bias=False)
        self.gate = mlp(WIDTH*2,25)
        self.register_buffer('beta',torch.tensor([beta[0]]*4+[beta[1]]*21))

    def forward(self,e,inst):
        context = self.mix(torch.cat((inst['query'],inst['interaction']),-1))
        gates = self.gate(torch.cat((self.amplitude(e.abs()),context),-1)).sigmoid()
        content = self.content(e)
        score = self.write(content*context).tanh()
        return inst['permission']*self.beta*gates*score, content


class Proposal(Writer):
    def __init__(self,beta):
        super().__init__(beta)
        self.nominate = Nominate()
        self.shadow = Writer(beta)

    def state_only(self,ins):
        frozen = {k:v.detach() for k,v in ins.items()}
        code = torch.cat((frozen['query'],frozen['interaction']),-1)
        return self.shadow(torch.cat((code,code.square()),-1),frozen)


class Risk(nn.Module):
    def __init__(self):
        super().__init__()
        self.label = nn.Embedding(25,16)
        self.node = nn.Linear(384,16)
        self.history = nn.Linear(HIST,16)
        self.pre = mlp(18,1,32)
        self.post = mlp(18+16+2,1,32)
        self.summary = nn.Linear(WIDTH*2,16)
        self.register_buffer('support',torch.zeros(25,2,2,dtype=torch.long))

    def context(self,s,st):
        return torch.cat((self.label.weight+self.node(s['nodes'])+self.history(st['h'])[:,None],features(margin(s,st))),-1)

    def before(self,s,st):
        err = self.pre(self.context(s,st)).squeeze(-1)
        b = st['p']>=s['tau']
        return torch.where(b, -err, err)

    def after(self,s,st,ins,obs):
        d = obs['proposal']
        pair = self.summary(torch.cat((obs['content'],ins['interaction']),-1))
        inputs = torch.cat((expand(self.context(s,st),d.shape[1]),pair[:,:,None].expand(-1,-1,25,-1),features(d)),-1)
        return self.post(inputs).squeeze(-1)


class Router(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(WIDTH*2+5,64),nn.SiLU())
        self.label = nn.Embedding(25,16)
        self.candidate = nn.Linear(64,16)
        self.hazard = mlp(16+7,2,24)
        self.immediate = mlp(16+7,2,24)
        self.feedback = nn.Linear(64,4)
        self.continue_cost = nn.Linear(64,1)
        nn.init.constant_(self.continue_cost.bias,-2.)

    def forward(self,ins,dist,side,p,prior_write,support):
        x = torch.cat((ins['query'],ins['interaction'],features(ins['margin']),
                       torch.stack((ins['overlap'],ins['remaining'],ins['op']),-1).float()),-1)
        z = self.shared(x)
        n = z.shape[1]
        context = torch.stack((dist,dist.abs(),side.float(),p,prior_write.float(),support.float()),-1)
        bilinear = self.candidate(z)[:,:,None,:]*self.label.weight
        features_j = torch.cat((bilinear,expand(context,n),ins['permission'][...,None].float()),-1)
        # An unseen candidate starts as a rare event, not a coin flip on all 25 outputs.
        return (self.hazard(features_j)-2.5,self.feedback(z),self.continue_cost(z).squeeze(-1),
                self.immediate(features_j)-2.5)


class Step(nn.Module):
    def __init__(self,opt):
        super().__init__()
        self.predict = Predictor(opt['sigma_floor'])
        self.proposal = Proposal(opt['beta'])
        self.approval = Risk()
        self.approval.shadow = Risk()
        self.route = Router()


def gain_terms(b,p,g):
    s = 1-2*b.float()
    g0,g1 = g.unbind(-1)
    rate = p*g1+(1-p)*g0
    return s*rate, 2*s*p*(1-p)*(g1-g0)


def reduce_gain(x,y,ref):
    result = []
    for i,sl in enumerate((slice(0,4),slice(4,25))):
        result.extend(((x[...,sl]/ref['den'][sl]).mean(-1), y[...,sl].sum(-1)/ref['total'][i]))
    return torch.stack(result,-1)*ref['n']


def utility(change,p,ref,selectivity=0.):
    return reduce_gain((2*p-ref['f'])*change+selectivity,(2*p-ref['overall'])*change+selectivity,ref)


def rank(gains,valid,cost,priority,force=False):
    # Positive weights on all coordinates implement a Pareto-monotone ordering; a dominated row cannot win.
    ok = (gains>=0).all(-1)&(gains[...,::2]>0).any(-1)&valid
    value = (gains*priority).sum(-1)
    cost = torch.zeros_like(value)+cost
    score = value-cost
    if not force:
        valid = ok & (score>0)
        # Only a more expensive purchase can win on price while being dominated on all four gains.
        if gains.shape[1]>1:
            alive = valid.clone()
            for j in range(0,gains.shape[1],25):
                target = gains[:,j:j+25,None]
                superior = (gains[:,None]>=target).all(-1)&(gains[:,None]>target).any(-1)
                alive[:,j:j+25] &= ~(superior & ok[:,None]).any(-1)
            valid = alive
    v = score.masked_fill(~valid,-torch.inf).amax(-1)
    tied = valid & (score==v[:,None])
    i = cost.masked_fill(~tied,torch.inf).argmin(-1)
    return i, v.isfinite()


class ActivePolicy(nn.Module):
    def __init__(self,names,cfg,opt):
        super().__init__()
        self.opt = opt
        self.reader = SceneReader(names,cfg)
        self.steps = nn.ModuleList([Step(opt),Step(opt)])
        g = torch.Generator().manual_seed(2626)
        self.register_buffer('feedback_map',torch.linalg.qr(torch.randn(DETAIL,WIDTH,generator=g)).Q)

    def menu(self,s,st,t,mode='live'):
        return self.steps[t].proposal.nominate(self.reader,s,st,mode)

    def rebind(self,s,st,t,fixed,mode='live'):
        menu = self.steps[t].proposal.nominate(self.reader,s,st,mode,fixed)
        fresh = choose(menu,fixed['index'])
        if not torch.equal(fresh['permission'],fixed['permission']):
            raise AssertionError('Locked instruction changed permissions')
        return fresh

    def price(self,s,st,t,ins,ref):
        step = self.steps[t]
        p = step.approval.before(s,st).sigmoid()[:,None]
        side = st['p']>=s['tau']
        dist = margin(s,st)
        changed = side!=(s['p0']>=s['tau'])
        classes = torch.arange(25,device=side.device)
        def supported(k):
            return self.steps[k].approval.support[classes,side.long()].amin(-1)>=self.opt['min_support']
        support = supported(t)
        logits,feedback,more,immediate = step.route(ins,dist,side,p[:,0],changed,support)
        unlocked = (s['p0']>0)&(s['p0']<1)
        # Non-crossing writes are never carried forward. A later change must be able to cross on its own.
        near = unlocked & (dist.abs()<=step.proposal.beta+1.e-5)
        can_undo = (support | ~changed).all(-1)
        direct = (ins['permission'] & (near&support)[:,None]) | (changed&can_undo[:,None])[:,None]
        future = ((near&supported(1))[:,None] & ~direct) if t==0 else torch.zeros_like(direct)
        # A navigation-only event must pay for, and follow, the actual downstream policy.
        g = logits.sigmoid()*direct[...,None]
        if not t:
            g = g+(logits-math.log(25.)).sigmoid()*future[...,None]*more.sigmoid()[...,None,None]
        rate,selective = gain_terms(side[:,None],p,g)
        out = dict(gain=utility(rate,p,ref,selective),g=g,reachable=direct|future,p=p,feedback=feedback,more=more,
                   quantity=utility(rate,p,ref),selective=reduce_gain(selective,selective,ref))
        if not t:
            once = immediate.sigmoid()*direct[...,None]
            r,u = gain_terms(side[:,None],p,once)
            out.update(once=once,direct=direct,one_gain=utility(r,p,ref,u),one_quantity=utility(r,p,ref),
                       one_selective=reduce_gain(u,u,ref))
        return out

    def observe(self,s,st,t,ins,active,mode='live',values=None):
        step = self.steps[t]
        if mode=='state_only':
            values = s['nodes'].new_zeros((*active.shape,2,DETAIL))
        elif values is None:
            values = self.reader.purchase(s,ins['centers'],ins['op'],active,mode)
        mu,sigma = step.predict(ins,st)
        valid = (torch.arange(DETAIL,device=values.device)<160)|ins['op'].bool()[...,None]
        if mode in ('mean','old_points'):
            valid = torch.ones_like(valid)
        e = innovation(values,mu.detach(),sigma.detach(),mode,valid)*active[...,None]
        d,content = step.proposal.state_only(ins) if mode=='state_only' else step.proposal(e,ins)
        d = d*active[...,None]
        locked = ((s['p0']==0)|(s['p0']==1))[:,None]
        d = d.masked_fill(locked,0)
        return dict(values=values,mu=mu,sigma=sigma,e=e,proposal=d,content=content,active=active)

    def approve(self,s,st,t,ins,obs,ref,mode='live'):
        risk = self.steps[t].approval
        if mode=='state_only':
            risk = risk.shadow
        if mode=='blind_approval':
            # Diagnostic: preserve the actual proposals and grants, remove the assessor's update only.
            pi = risk.before(s,st).sigmoid()[:,None].expand_as(obs['proposal'])
        else:
            pi = risk.after(s,st,ins,obs).sigmoid()
        return self.adjudicate(s,st,ins,obs,ref,pi,risk,mode)

    def adjudicate(self,s,st,ins,obs,ref,pi,risk,mode='live'):
        if pi.shape!=obs['proposal'].shape:
            raise ValueError('One posterior is required for each proposed label')
        b = (st['p']>=s['tau']).long()
        b0 = (s['p0']>=s['tau']).float()
        ix = torch.arange(25,device=b.device)
        support = risk.support[ix,b].amin(-1)>=self.opt['min_support']
        can_undo = (support | (st['z']==st['z0'])).all(-1)
        valid = ins['permission'] & support[:,None] & obs['active'][...,None] & (obs['proposal']!=0)
        valid &= (((st['z'][:,None]+obs['proposal']).sigmoid()>=s['tau'])!=b[:,None].bool())
        main = valid & (ins['question'][...,None]==ix)
        other = valid & ~main
        zero = torch.zeros_like(valid)
        masks = torch.stack((zero,main,other,valid,zero),2)
        if mode=='joint_approval':
            masks[:,:,1:3] = False
            masks[:,:,3] &= (valid==ins['permission']).all(-1,keepdim=True)
        z = st['z'][:,None,None,:]+obs['proposal'][:,:,None,:]*masks
        z[:,:,4] = st['z0'][:,None]
        prob = torch.where(z==st['z0'][:,None,None],s['p0'][:,None,None],z.sigmoid().double())
        terminal = (prob>=s['tau']).float()
        # A previously approved bit without new support stays fixed, and cannot veto unrelated decisions.
        gain = utility((terminal-b0[:,None,None])*support[:,None,None],pi[:,:,None],ref)
        scores = (gain*ref['priority']).sum(-1)
        feasible = (gain>=0).all(-1)&(gain[...,::2]>0).any(-1)
        feasible[:,:,0] = (gain[:,:,0]>=0).all(-1)
        feasible[:,:,4] = can_undo[:,None]
        # First index wins exact ties: keep, single primary, single secondary, both, rollback.
        winner = scores.masked_fill(~feasible,-torch.inf).argmax(2)
        winner = torch.where(obs['active']&feasible.any(2),winner,torch.zeros_like(winner))
        def selected(x):
            return x.gather(2,winner[:,:,None,None].expand(-1,-1,1,x.shape[-1])).squeeze(2)
        after = selected(z)
        return dict(z=after,p=selected(prob),approved=selected(masks),undo=winner==4,
                    increment=after-st['z'][:,None],pi=pi,risk_support=support,terminal_gain=selected(gain))

    def advance(self,st,ins,obs,decision):
        if ins['question'].size(1)!=1:
            raise ValueError('Only a purchased instruction can advance history')
        active = obs['active'][:,0]
        history = (obs['e'][:,0]@self.feedback_map+ins['query'][:,0]+ins['interaction'][:,0]).tanh()
        return dict(z=decision['z'][:,0],p=decision['p'][:,0],z0=st['z0'],
                    h=torch.where(active[:,None],history,st['h']),spent=st['spent']+active.long(),
                    used=torch.where(active[:,None],ins['centers'][:,0],st['used']),
                    op=torch.where(active,ins['op'][:,0],st['op']))

    def select(self,s,st,t,ref,mode='live',force=None):
        menu = self.menu(s,st,t,mode)
        prices = self.price(s,st,t,menu,ref)
        gains = prices['gain']
        costs = self.opt['cost_per_read']*(1+prices['more'].sigmoid()*(1-t))
        quantity,selective = prices['quantity'],prices['selective']
        short = torch.zeros_like(st['spent'],dtype=torch.bool)
        if t==0 and force is None and mode not in ('static','fixed_stop','diverse','sensitivity','risk_only','random_address'):
            # A one-read commitment is a different policy, supervised by the actual immediate endpoint.
            n = gains.size(1)
            both = torch.cat((prices['one_gain'],gains),1)
            fees = torch.cat((torch.full_like(costs,self.opt['cost_per_read']),costs),1)
            i,act = rank(both,menu['legal'].repeat(1,2),fees,ref['priority'])
            short = i<n
            i = i%n
            gains = torch.where(short[:,None,None],prices['one_gain'],gains)
            costs = torch.where(short[:,None],fees[:,:n],costs)
            quantity = torch.where(short[:,None,None],prices['one_quantity'],quantity)
            selective = torch.where(short[:,None,None],prices['one_selective'],selective)
        else:
            i,act = rank(gains,menu['legal'],costs,ref['priority'],force is not None)
        if mode in ('static','diverse','sensitivity','risk_only','random_address','fixed_stop'):
            if mode in ('static','fixed_stop'):
                val = -menu['index'].float()
            elif mode == 'diverse':
                val = -menu['overlap'].float()+.01*menu['score'].sum(-1)
            elif mode == 'sensitivity':
                val = -menu['margin'].abs()+menu['score'].abs().sum(-1)
            elif mode == 'risk_only':
                uncertainty = (st['p']>=s['tau']).float()-prices['p'][:,0]
                val = take(uncertainty.abs(),menu['question'])
            else:
                val = ((menu['index']+17*t)*37%101).float()
            i = val.masked_fill(~menu['legal'],-torch.inf).argmax(1)
            if mode=='fixed_stop':
                chosen = take(gains,i)
                act = (chosen>=0).all(1)&((chosen*ref['priority']).sum(1)>self.opt['cost_per_read'])
        if force is not None:
            act = force & menu['legal'].any(1)
        if t:
            act &= st['spent']>0
        return choose(menu,i), act, dict(predicted=take(gains,i),expected_cost=take(costs,i),quantity=take(quantity,i),
                    selective=take(selective,i),policy_feedback=take(prices['feedback'],i),commit_one=short&act,
                    conditional_gain=prices['gain'],one_gain=prices.get('one_gain',gains),
                    options=menu['legal'].sum(1),candidate_centers=menu['centers'],candidate_gain=gains,
                    candidate_legal=menu['legal'],pre_risk=prices['p'][:,0])

    def perform(self,s,st,t,ins,active,ref,mode='live',values=None):
        obs = self.observe(s,st,t,ins,active[:,None],mode,values)
        result = self.approve(s,st,t,ins,obs,ref,mode)
        nxt = self.advance(st,ins,obs,result)
        return nxt,dict(ins=ins,obs=obs,decision=result,before=st,after=nxt)

    def forward(self,s,ref,budget=2,mode='live',counts=None,override=None):
        if budget not in (0,1,2):
            raise ValueError('Unsupported budget')
        st = start(s)
        trace = []
        for t in range(budget):
            address_state = st
            if t and mode in ('preplanned','wrong_feedback','no_feedback'):
                from .ci26_reserve import control_state
                if mode == 'wrong_feedback':
                    address_state = dict(st,h=st['h'].roll(1,0))
                else:
                    address_state = dict(st,h=torch.zeros_like(st['h']))
                    if mode=='preplanned':
                        address_state.update(p=s['p0'],z=st['z0'])
                address_state = control_state(address_state,mode)
            inst,act,pred = self.select(s,address_state,t,ref,mode,None if counts is None else counts>t)
            if t and counts is None:
                act &= ~trace[0]['price']['commit_one']
            if address_state is not st:
                if 'reserve' in st:
                    # A mismatched history can steer the next address, never grant another image a write.
                    st = control_state(st,'no_feedback')
                inst = self.rebind(s,st,t,inst,mode)
            values = None
            if override:
                inst,act,values = override(s,st,t,inst,act,pred)
            nxt,record = self.perform(s,st,t,inst,act,ref,mode,values)
            record['price'] = pred
            trace.append(record)
            st = nxt
        return st,trace
