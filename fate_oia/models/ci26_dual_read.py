"""One purchased tensor, different task-specific innovations, a single joint decision."""
import torch

from .ci26_policy import start,innovation
from .ci26_repair import valid_channels


def task_merge(a,r):
    if a.shape!=r.shape or a.shape[-1]!=25:
        raise ValueError('Expected aligned four-action and 21-reason observations')
    return torch.cat((a[...,:4],r[...,4:]),-1)


def split_observation(policy,s,st,t,ins,obs,ref,*,swap=False,prior_reason=False):
    if policy.reserve or not policy.reader.wide:
        raise ValueError('Requires a wide reader without a reserve')
    step = policy.steps[t]
    values,mu,sigma = [obs[k] for k in ('values','mu','sigma')]
    def branch(kind):
        mask = valid_channels(ins['op'],values.size(-1),kind)
        contrast = innovation(values,mu,sigma,'unconditional',mask)
        if kind=='raw':
            e = contrast
        else:
            rms = (contrast.square().sum(-1,keepdim=True)/mask.sum(-1,keepdim=True)).sqrt()
            e = innovation(values,mu,sigma,'no_anchor',mask)*rms/(rms+policy.repair['anchor_floor'])
        e = e*obs['active'][...,None]
        proposal,content = step.proposal(e,ins)
        proposal = proposal.masked_fill(((s['p0']==0)|(s['p0']==1))[:,None],0)
        view = dict(obs,proposal=proposal,content=content,e=e)
        return proposal,step.approval.after(s,st,ins,view)
    raw,small = branch('raw'),branch('compressed')
    action,reason = (small,raw) if swap else (raw,small)
    proposal = task_merge(action[0],reason[0])
    after_reason = step.approval.before(s,st)[:,None] if prior_reason else reason[1]
    pi = task_merge(action[1],after_reason).sigmoid()
    mixed = dict(obs,proposal=proposal)
    # Keep the shared content for navigation. Each side's posterior was computed
    # from its own view before a single feasibility/rollback comparison.
    return mixed,policy.adjudicate(s,st,ins,mixed,ref,pi,step.approval)


def dual(policy,s,ref,*,fixed=None,swap=False,prior_reason=False,retain=False,mode='live'):
    if mode not in ('live','displaced','no_content','preplanned'):
        raise ValueError('Unknown evidence intervention')
    if (mode!='live')!=(fixed is not None):
        raise ValueError('Counterfactual arms require a live purchase schedule')
    st,path = start(s),[]
    for t in range(2):
        if fixed is None:
            ins,on,price = policy.select(s,st,t,ref)
            if t:
                on = on & ~path[0]['price']['commit_one']
        else:
            source = fixed[t]
            on = source['obs']['active'][:,0]
            if t and mode=='preplanned':
                blind = dict(start(s),spent=st['spent'],used=st['used'],op=st['op'])
                inst,_,price = policy.select(s,blind,t,ref,force=on)
            else:
                inst,price = source['ins'],source['price']
            ins = policy.rebind(s,st,t,inst)
            if (on&~ins['legal'][:,0]).any():
                raise ValueError('Control attempted an unavailable purchase')
        values = None
        if mode=='displaced':
            from fate_oia.engine.ci26_residual import disjoint_sites
            cells,sites = disjoint_sites(policy.reader,ins,t+1)
            values = policy.reader.purchase(s,cells,ins['op'],on[:,None],sites=sites)
        obs = policy.observe(s,st,t,ins,on[:,None],values=values)
        if mode=='no_content':
            obs = dict(obs,values=obs['values']*0,mu=obs['mu']*0,e=obs['e']*0,content=obs['content']*0)
        obs,d = split_observation(policy,s,st,t,ins,obs,ref,swap=swap,prior_reason=prior_reason)
        if t and retain:
            veto = d['undo']
            d = dict(d,p=torch.where(veto[...,None],st['p'][:,None],d['p']),
                     z=torch.where(veto[...,None],st['z'][:,None],d['z']),
                     increment=d['increment'].masked_fill(veto[...,None],0.),undo=torch.zeros_like(veto))
        nxt = policy.advance(st,ins,obs,d)
        path.append(dict(ins=ins,obs=obs,decision=d,before=st,after=nxt,price=price))
        st = nxt
    if fixed is not None and not torch.equal(st['spent'],fixed[-1]['after']['spent']):
        raise AssertionError('Counterfactual cost mismatch')
    if (mode=='no_content' and not torch.equal(st['p'],s['p0'])) or not torch.equal(st['p'][st['spent']==0],s['p0'][st['spent']==0]):
        raise AssertionError('Output changed without evidence')
    return st,path
