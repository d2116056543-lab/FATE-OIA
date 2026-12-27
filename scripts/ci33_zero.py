"""Streaming, reason-only likelihood probes on the 12 side predicates of a frozen RGB head."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import ci33_increment as inc

ARMS = ('standard','reported','flat','product','joint')
FLIP = [3,4,5,0,1,2,9,10,11,6,7,8]
PLAN = dict(arms=list(ARMS), seed=310728, batch=30, steps=389, lr=.003, wd=.01,
            use_action_targets=False, cache=False, test=False, mirror=.25, frozen=True,
            primary='joint', sup_ap=.01, silent_auc=.005, shared_gate='one per role, both sides')


def inventory(y):
    out = []
    for start, end in [(4,7),(7,13),(13,16),(16,19),(19,22),(22,25)]:
        x = y[:, start:end].astype(np.int64); n = x.sum(1)
        out.append(dict(start=start,end=end,counts=[int((n==0).sum()),int((n==1).sum()),int((n>=2).sum())],
                        pairs=(x.T@x).tolist()))
    return out


def likelihood(l, gate, target):
    # An unreported block has two latent paths; this is not a claim about human intent.
    any_label = target.bool().any(-1)
    log_empty = F.logsigmoid(-l).sum(-1)
    observed = F.logsigmoid(gate) - F.binary_cross_entropy_with_logits(l,target,reduction='none').sum(-1)
    zero = torch.logaddexp(F.logsigmoid(-gate),F.logsigmoid(gate)+log_empty)
    return -torch.where(any_label,observed,zero)


class Probes(nn.Module):
    def __init__(self, reasons):
        super().__init__()
        r = torch.as_tensor(np.vstack([reasons,reasons[:,FLIP]]),dtype=torch.float32).reshape(-1,4,3)
        rate = (r.sum(0)+1)/(len(r)+2)
        obs = (r.any(-1).float().sum(0)+1)/(len(r)+2)
        # Initialize both product models at the same marginal as the plain probe.
        prop = obs[[0,2]].sqrt().clamp(.15,.95)
        conditional = (r.sum(0)+1)/(r.any(-1).float().sum(0)[:,None]+2)
        latent = rate/prop.repeat_interleave(2)[:,None]
        init = torch.stack([rate,conditional,rate,latent,latent]).clamp(.0001,.9999).logit()
        self.bias = nn.Parameter(init)
        self.local = nn.Parameter(torch.zeros(5,4,3,128))
        self.global_w = nn.Parameter(torch.zeros(3,2,128))
        self.global_b = nn.Parameter(torch.stack([torch.zeros_like(prop),prop.logit(),prop.logit()]))

    def forward(self, hr, avg, target=None):
        hr = hr.reshape(-1,4,3,128)
        x = (self.local[:,None]*hr[None]).sum(-1)+self.bias[:,None]
        g = (self.global_w[:,None]*F.layer_norm(avg,(128,))[None,:,None]).sum(-1)+self.global_b[:,None]
        g = g.repeat_interleave(2,-1)
        flat = x[2]+g[0,:,:,None]
        if target is None:
            return torch.stack([x[0].sigmoid(),x[1].sigmoid(),flat.sigmoid(),x[3].sigmoid(),x[4].sigmoid(),
                                x[3].sigmoid()*g[1,:,:,None].sigmoid(),x[4].sigmoid()*g[2,:,:,None].sigmoid()],1).flatten(2)
        t = target.reshape(-1,4,3); mask=t.bool().any(-1)
        def bce(v):
            return F.binary_cross_entropy_with_logits(v,t,reduction='none').sum(-1)
        lp = F.logsigmoid(x[3])+F.logsigmoid(g[1])[:,:,None]
        lp0 = torch.logaddexp(F.logsigmoid(-g[1])[:,:,None],F.logsigmoid(g[1])[:,:,None]+F.logsigmoid(-x[3]))
        product = -(t*lp+(1.-t)*lp0).sum(-1)
        return torch.stack([bce(x[0]).mean(),(bce(x[1])*mask).sum()/mask.sum().clamp_min(1),
                            bce(flat).mean(),product.mean(),likelihood(x[4],g[2],t).mean()])/3.


@torch.no_grad()
def read_features(p,h,raw):
    # Intercept the value half of this same projection, without an extra encoder or feature cache.
    av = []
    def mean_hook(_,args,kv):
        av.append(inc.norm(kv.chunk(2,-1)[1]).mean(1))
    handle = h['detail'].kv.register_forward_hook(mean_hook)
    try:
        s = inc.extract(p.mod,h,raw,False)
    finally:
        handle.remove()
    return s, s['hr'][:,9:], av[0]


@torch.no_grad()
def intervene(p,h,s,pred):
    m=h['detail']; owner=inc.old.mapping('paired',s['r'].device)
    role=torch.cat([m.role[0](s['hr'][:,:15]),m.role[1](s['hr'][:,15:])],1)
    mask=F.one_hot(owner,4).float().T
    base=s['r'].sigmoid()
    def change(prob):
        c=mask@(role*torch.cat([base[:,:9],prob],1).unsqueeze(-1))
        out,aux,_,_=inc.read(p.mod,h,dict(s,c=c),inc.norm(m.aq+m.cond(c)))
        return out['z'],aux['aa']>0
    live,used=change(base[:,9:]); acts=[];counts=[]
    for prob in [*pred.unbind(1),pred[:,4,FLIP]]:
        v,a=change(prob)
        if not torch.equal(v[:,4:],live[:,4:]):raise ValueError('Reason readout interference')
        acts.append(v[:,2:4]);counts.append((a[:,2:4]&~used[:,2:4]).sum(-1).byte())
    return dict(views=live,probes=pred,acts=torch.stack(acts,1),changed=torch.stack(counts,1))
