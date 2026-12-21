"""Evidence kept off the decision path until a disjoint second observation corroborates it."""
import torch


def weak(s,st,inst,d,active,supported):
    side = (st['p']>=s['tau'])[:,None]
    toward = torch.where(side,d<0,d>0)
    changed = ((st['z'][:,None]+d).sigmoid()>=s['tau'])!=side
    permitted = inst['permission'] & supported[:,None] & active[...,None]
    return torch.where(permitted & toward & ~changed,d,0.)


def available(st,inst):
    overlap = (inst['centers'][...,None]==st['used'][:,None,None,:]).any((-1,-2))
    disjoint = ~overlap & inst['legal'] & (st['spent'][:,None]==1)
    return st['reserve'][:,None] * (disjoint[...,None] & inst['permission'])


def corroborate(d,credit,limit):
    # Respect the original total correction envelope, not a doubled write budget.
    agree = (d*credit)>0
    return torch.where(agree,(d+credit).clamp(min=-limit,max=limit),d)


def control_state(st,mode,donors=None):
    if 'reserve' not in st:
        return st
    if mode=='wrong_feedback':
        other = st['reserve'].roll(1,0) if donors is None else st['reserve'][donors]
        return dict(st,reserve=other)
    return dict(st,reserve=torch.zeros_like(st['reserve']))
