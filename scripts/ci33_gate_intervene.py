"""Within-model support exposure and path intervention; no oracle or changed thresholds."""
import torch
from torch.nn import functional as F
import ci33_witness as witness
from ci29_parent import check

ARMS=['boost','query','score','swapped','remove']


def moves(g,roles):
    p=g[:,9:15].reshape(-1,2,3);r=roles[:,9:15].reshape(len(p),2,3,-1)
    mass=p.sum(-1);base=(p[...,None]*r).sum(2)
    # Leave high-mass groups alone. No relabeling and no reallocation within a triplet.
    gain=(mass.clamp_min(1e-15).rsqrt()-1).clamp_min(0.)
    change=base*gain[...,None]
    # Use the other side's normalized evidence, not its (possibly zero) gain.
    opposite=F.normalize(base[:,[1,0]],dim=-1)*change.norm(dim=-1,keepdim=True)
    return change,opposite,-base,mass


def probe(p,raw,field,local,aux,roles):
    m=p.net['detail'];f=p.net['field'];a=aux['aa'];c=aux['c'];z=local['z']
    k,v=m.kv(raw.flatten(1,2)).chunk(2,-1);k=F.layer_norm(k+m.pos(f.geo),(128,));v=F.layer_norm(v,(128,))
    vc=v-v.mean(1,keepdim=True)
    def run(q,s):
        h,att=witness.read(F.layer_norm(m.aq+m.cond(q),(128,)),k,vc,96)
        u=m.path[0](h)+m.path[1](s)+m.path[2](h*m.path[3](s).tanh())
        da=(F.gelu(F.layer_norm(u,(128,)))*m.aout).sum(-1)
        e=field['energy']+da@f.states.T
        return p.mod.addon.marginal(e,f.states),att
    orig,att=run(c,c);check(torch.equal(orig,z[:,:4]) and torch.equal(att,a),'Not the same head')
    inc,wrong,neg,mass=moves(z[:,4:].sigmoid(),roles)
    torch.testing.assert_close(inc.norm(dim=-1),wrong.norm(dim=-1),rtol=1e-5,atol=1e-6)
    changes=[];addr=[]
    for arm in ARMS:
        t=c.clone();t[:,2:]+=wrong if arm=='swapped' else neg if arm=='remove' else inc
        value,moved=run(c if arm=='score' else t,c if arm=='query' else t)
        check(torch.equal(moved[:,:2],a[:,:2]) and (moved.gt(0).sum(-1)==96).all(),'Address drift')
        if arm=='score':check(torch.equal(moved,a),'Address changed in score control')
        if arm=='boost':boost=moved
        if arm=='query':check(torch.equal(moved,boost),'Different addresses for identical query')
        changes.append(value);addr.append((moved.gt(0)&a.eq(0)).sum(-1)[:,2:].byte())
    def pair(x):return torch.stack(x.chunk(2),1).cpu().numpy()
    return dict(gate_actions=pair(torch.stack(changes,1)),gate_cells=pair(torch.stack(addr,1)),
                gate_mass=pair(mass),gate_change=pair(inc.norm(dim=-1)))
