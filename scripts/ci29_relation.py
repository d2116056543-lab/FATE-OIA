"""Weakly supervised directional predicates on top of a frozen SplitRead model."""
import torch
from torch import nn
from torch.nn import functional as F


# Raw BDD-OIA columns, not the old grammar order. Each row is (support, restriction).
# Scope: front / left / right. Templates: connectivity / interaction / rule.
EDGES = (((1,),()), ((0,),(3,4,5,6)), ((2,),(7,8)),
         ((10,),(16,)), ((9,),(15,)), ((11,),(17,)),
         ((13,),(19,)), ((12,),(18,)), ((14,),(20,)))
WRONG = (3,4,5,6,7,8,3,4,5)


def membership():
    m=torch.zeros(9,21)
    for i,(pos,neg) in enumerate(EDGES):
        m[i,list(pos)]=1
        m[i,list(neg)]=-1
    if not torch.equal(m.abs().sum(0),torch.ones(21)):
        raise ValueError('Invalid or duplicated relation edge')
    return m


def weak_targets(y, m):
    # An unreported condition is not a verified negative state. Multi-state rows abstain.
    pos=(y[:,4:]@m.clamp_min(0).T)>0
    neg=(y[:,4:]@(-m).clamp_min(0).T)>0
    return pos.float(), (pos^neg).float(), (pos|neg).float()


def zscore(x):
    return F.layer_norm(x,(x.shape[-1],))


class Relations(nn.Module):
    def __init__(self, h, tau, anonymous=False):
        super().__init__()
        self.anonymous=anonymous
        m=membership()
        self.register_buffer('edge',m)
        self.register_buffer('tau',torch.as_tensor(tau,dtype=torch.float32).logit())
        self.register_buffer('geo',h.geo.detach().cpu().clone())
        self.register_buffer('other',torch.tensor(WRONG))
        self.register_buffer('template',torch.arange(9)%3)
        self.register_buffer('scope',torch.arange(9)//3)
        self.register_buffer('base',h.prior.detach().cpu().clone())
        self.register_buffer('actions',torch.tensor([0,0,1,2,2,2,3,3,3]))
        self.keys=nn.Sequential(nn.LayerNorm(1152),nn.Linear(1152,32,bias=False))
        self.query=nn.Linear(25,9*32)
        self.geo_key=nn.Linear(6,9,bias=False)
        self.proj=nn.Sequential(nn.LayerNorm(1152),nn.Linear(1152,48,bias=False),nn.LayerNorm(48))
        self.slot=nn.Embedding(3,48)
        self.a=nn.Linear(48,32,bias=False)
        self.b=nn.Linear(48,32,bias=False)
        self.compare=nn.Sequential(nn.Linear(48*3+32+6,64),nn.GELU(),nn.LayerNorm(64))
        self.read=nn.Linear(64,21)
        self.state=nn.Linear(64,1)
        self.report=nn.Linear(64,1)
        self.policy=nn.Sequential(nn.Linear(25+9*3,64),nn.GELU(),nn.Linear(64,9))

    def locate(self, raw, x):
        z=x['z'].detach()
        k=self.keys(raw.mean(2))
        q=self.query(z.tanh()).reshape(len(raw),9,32)
        score=(q@k.transpose(1,2))/32**.5+self.geo_key(self.geo).T
        # The same number of learned visual queries without semantic spatial anchors.
        anchor=x['att'][:,4:25].detach()
        if self.anonymous:
            anchor=anchor.mean(1,keepdim=True).expand(-1,9,-1)
        else:
            anchor=self.edge.abs()@anchor
        score=zscore(score)+.85*zscore((anchor+1e-6).log())
        # Counter-region: different cell at the same elevation, with lower evidence.
        addr=score.topk(4,-1).indices
        row=addr//16
        row_ids=row[...,None]*16+torch.arange(16,device=z.device)
        row_score=score.gather(2,row_ids.flatten(2)).view_as(row_ids)
        low=(row_score+.08*(row_ids-addr[...,None]).abs()).masked_fill(
            (row_ids-addr[...,None]).abs()<3,torch.inf)
        low=low.masked_fill((row_ids[...,None]==addr[:,:,None,None,:]).any(-1),torch.inf)
        ctrl=row*16+low.argmin(-1)
        mass=score.gather(2,addr).softmax(-1)
        d=(z-self.tau).abs()
        u=(1./(1.+d[:,4:]))@self.edge.abs().T/self.edge.abs().sum(-1)
        a=1./(1.+d[:,:4]); a=a[:,self.actions]
        a[:,:3]=torch.maximum(a[:,:3],1./(1.+d[:,1:2]))
        policy=self.policy(torch.cat([z.tanh(),u,a,mass.detach().amax(-1)],1))
        return dict(addr=addr,ctrl=ctrl,mass=mass,policy=policy,uncertainty=.5*(a+u))

    def budget(self,plan):
        prob=plan['policy'].sigmoid()
        rank=.5*prob+.5*plan['uncertainty']
        val,idx=rank.topk(2,1)
        take=val>=val.new_tensor([.39,.48])
        return torch.zeros_like(prob).scatter(1,idx,take.float()).bool()

    def read_cells(self, raw, plan, selected, wrong=False):
        # Only executed requests index the fine 25-patch blocks. No features are stored.
        i,j=selected.nonzero(as_tuple=True)
        src=self.other[j] if wrong else j
        high,low=[plan[k][i,src] for k in ('addr','ctrl')]
        w=plan['mass'][i,src]
        ij=torch.cat((high,low),1)
        patches=self.proj(raw[i[:,None],ij])
        code=self.slot(self.template[j])
        att=(patches*code[:,None,None,:]).sum(-1)/48**.5
        cells=(patches*att.softmax(-1)[...,None]).sum(2)
        target,control=cells.chunk(2,1)
        pair=self.a(target)*self.b(control)
        rel=self.geo[high]-self.geo[low]
        parts=torch.cat((target,control,target-control,pair,rel),-1)
        f=self.compare((w[...,None]*parts).sum(1))
        state=self.state(f).squeeze(-1)
        report=self.report(f).squeeze(-1)
        # Weak semantic evidence: only sign the state when the two sides are defined.
        named=0. if self.anonymous else .4*state.tanh()[:,None]*self.edge[j]
        confidence=.25+.75*report.sigmoid()
        dr=1.2*(self.read(f)+named).tanh()*confidence[:,None]*self.edge[j].abs()
        result=raw.new_zeros((len(raw),9,21))
        result[i,j]=dr
        return result,state,report

    def loss(self,raw,x,z,y,plan):
        # Explore all nine candidates during fitting, then distil their observed marginal
        # utility into a pre-read router. It cannot see addresses' fine values at inference.
        dr,state,report=self.read_cells(raw,plan,torch.ones_like(plan['policy'],dtype=torch.bool))
        target,valid,reported=weak_targets(y,self.edge)
        w=((1.-self.base[4:])/self.base[4:]).sqrt().clamp(1.,5.)
        def risk(r):
            return F.binary_cross_entropy_with_logits(r+w.log(),y[:,4:],pos_weight=w,reduction='none')
        base=z[:,4:].detach()
        r=dr.sum(1)
        after=risk(base+r)
        gain=(risk(base)-after.detach())@self.edge.abs().T/self.edge.abs().sum(-1)
        cost=(gain.abs()*12).clamp(.05,1.)
        value=F.binary_cross_entropy_with_logits(plan['policy'],(gain>.001).float(),weight=cost)
        active=plan['policy'].detach().sigmoid()@self.edge.abs()
        loss=(after*(.75+active)).mean()+.3*risk(x['z'][:,4:]+r).mean()
        aux=F.binary_cross_entropy_with_logits(report.view_as(reported),reported)
        state_loss=F.binary_cross_entropy_with_logits(state.view_as(target),target,reduction='none')
        if self.anonymous:
            # No named targets; both gates can still learn from the final label loss.
            aux=0.*aux
        else:
            aux=aux+(state_loss*valid).sum()/valid.sum().clamp_min(1.)
        return loss+.07*aux+.4*value+.002*r.square().mean()


def apply_delta(p, raw, x, dr, query=True, energy=True):
    """Replace, do not double count, the frozen signed reason-to-action support."""
    d=p.mod.addon; sr=p.mod.reader; field=p.net['field']; h=p.net['local']
    r=x['z'][:,4:]; r1=r+dr
    b=field.prior[4:].logit()
    ds=(d.center(r1,b)-d.center(r,b))@(field.signs*F.softplus(field.factor)).T
    e=x['energy']+ds@field.states.T if energy else x['energy']
    q=torch.cat([d.marginal(e,h.states),r1],1)
    g,v=sr.propose(h,raw,q if query else x['z'])
    return sr.update(d,h,dict(z=q,energy=e),g,v)['z']
