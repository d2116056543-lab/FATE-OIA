"""Predicate-conditioned action retrieval with a protected local reverse path."""
import copy
import math
import torch
from torch import nn
from torch.nn import functional as F
from ci29_parent import check
from ci33_spatial import grid,cells,geometry
import ci33_increment as diag
import ci33_witness as old
import ci30_predicate as dec

ARMS=('original','private','scrambled','spatial','boundary')
# ACR source decomposition assigned the entire class-16 loss to the raw predicate path.
INCLUDE_LAT=True
PLAN=dict(old.PLAN,primary='spatial',alternative='boundary',depth=[3,7,12],pool=384,band=.25,
          radius=.1,projection=32,seed_perm=99157,seed_conv=38133,thresholds='inherited',
          min_reason=.505,min_tp_reason=-1,tail_n=50,tail_contribution=-.002,
          min_action=.7568,min_tp_action=10,min_tp_spatial=5,min_tp_boundary=4)


class LocalContext(nn.Module):
    def __init__(self):
        super().__init__()
        self.down=nn.Conv2d(1152,96,1,groups=3,bias=False)
        self.context=nn.Conv2d(96,96,3,padding=1,groups=96,bias=False)
        self.norm=nn.GroupNorm(12,192)
        self.up=nn.Linear(192,256,bias=False)
        nn.init.normal_(self.up.weight,std=.02)
        gen=torch.Generator().manual_seed(PLAN['seed_perm'])
        idx=torch.randperm(3600,generator=gen)
        self.register_buffer('idx',idx);self.register_buffer('undo',idx.argsort())

    def forward(self,raw,sham,skip=None):
        x=grid(raw.flatten(1,2).transpose(1,2))
        u=self.down(x)
        if skip is not None:
            mask=(torch.arange(3,device=u.device)!=skip).repeat_interleave(32)
            u=u*mask[None,:,None,None]
        if sham:u=u.flatten(2).index_select(2,self.idx).reshape_as(u)
        diff=u-F.avg_pool2d(u,3,1,1,count_include_pad=False)
        feat=F.gelu(self.norm(torch.cat((self.context(u),diff),1)))
        if sham:feat=feat.flatten(2).index_select(2,self.undo).reshape_as(feat)
        return self.up(cells(feat).transpose(1,2))


def build(ref,include_lat=False):
    geometry(ref['field'].geo)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(PLAN['seed_conv'])
        spatial=LocalContext().to(ref['detail'].aq.device)
    nets=nn.ModuleDict({'original':copy.deepcopy(ref)})
    for k in ARMS[1:]+(('private_lat',) if include_lat else ()):
        h=copy.deepcopy(ref);m=h['detail']
        m.action_kv=copy.deepcopy(m.kv);m.action_pos=copy.deepcopy(m.pos)
        if k in ('spatial','scrambled'):m.context=copy.deepcopy(spatial)
        nets[k]=h
    return nets


def state(h,raw,arm,mode='live'):
    f,m=h['field'],h['detail'];field=f(raw);x=raw.flatten(1,2)
    z=diag.dual.bridge(field['z'],old.PLAN['bridge'])
    kr,vr=m.kv(x).chunk(2,-1);kr=diag.norm(kr+m.pos(f.geo));vr=diag.norm(vr)
    q=diag.norm(m.rq(z.tanh()).reshape(len(z),21,128));hr,ar=old.read(q,kr,vr,48)
    r=z[:,4:]+(hr*m.rout).sum(-1)
    hr0=hr.detach();roles=torch.cat((m.role[0](hr0[:,:15]),m.role[1](hr0[:,15:])),1)
    c=F.one_hot(old.mapping('paired',x.device),4).float().T@(roles*r.detach().sigmoid().unsqueeze(-1))
    kv=m.action_kv(x)
    if hasattr(m,'context') and mode!='off':
        skip={'drop3':0,'drop7':1,'drop12':2}.get(mode)
        kv=kv+PLAN['radius']*m.context(raw,arm=='scrambled',skip)
    k,v=kv.chunk(2,-1);k=diag.norm(k+m.action_pos(f.geo));v=diag.norm(v)
    live,static,_=diag.queries(m,c,False)
    return dict(field=field,energy=field['energy'].detach(),k=k,v=v-v.mean(1,keepdim=True),
                hr=hr,ar=ar,r=r,c=c,live=live,static=static)


def weights(scores,soft):
    a,i=scores.topk(96,-1)
    hard=torch.zeros_like(scores).scatter(2,i,a.softmax(-1))
    if not soft:return hard
    # The forward read is bit-identical to the hard reference, including at ties.
    # Backpropagate the extra gate derivative only, not a second softmax gradient.
    val,ix=scores.topk(PLAN['pool'],-1)
    threshold=(.5*(val[:,:,95:96]+val[:,:,96:97])).detach()
    gate=F.logsigmoid((val-threshold)/PLAN['band'])
    proxy=(val.detach()+gate).softmax(-1)
    return hard+torch.zeros_like(scores).scatter(2,ix,proxy-proxy.detach())


def branch(mod,h,s,arm):
    m,f=h['detail'],h['field'];c=s['c']
    scores=s['live']@s['k'].transpose(1,2)/math.sqrt(128)
    a=weights(scores,arm=='boundary' and h.training);v=a@s['v'];direct=m.path[0](v)
    def delta(u):return (F.gelu(diag.norm(u))*m.aout).sum(-1)
    da=delta(direct+m.path[1](c)+m.path[2](v*m.path[3](c).tanh()))
    energy=s['energy']+da@f.states.T
    local=dict(energy=energy,z=torch.cat((mod.addon.marginal(energy,f.states),s['r']),1))
    both=diag.dual.joint(h,local['z'],None);action=old.action_mix(local['z'][:,:4])
    z=torch.cat((action,both[:,4:]),1)
    return local,dict(h=v,c=c,aa=a,disc=delta(direct),scores=scores),z,both


def probe(h,s,b,arm):
    local,aux,_,both=b;m=h['detail'];f=h['field']
    act=local['z'][:,:4].sum()+F.cosine_similarity(aux['h'],s['c'].detach(),dim=-1).square().mean()
    reason=s['r'].sum();ap=[m.action_kv.weight,m.action_pos.weight,m.aq,m.cond[-1].weight,m.path[2].weight,
                          m.role[0].weight,m.role[1].weight,m.aout]
    if hasattr(m,'context'):ap+=[m.context.down.weight,m.context.up.weight,m.context.context.weight]
    rp=[m.kv.weight,m.pos.weight,m.rq.weight,m.rout]
    def grads(out,params):return torch.autograd.grad(out,params,allow_unused=True,retain_graph=True)
    for out,params in [(act,rp+[s['hr'],s['field']['energy']]),(reason,ap)]:
        check(all(v is None or not v.any() for v in grads(out,params)),'Branch leaks')
    norms=[float(q.norm()) for q in grads(act,ap)+grads(reason,rp)]
    check(all(0<q<math.inf for q in norms),'Inactive path')
    g=grads(act,[aux['scores']])[0];aa=aux['aa'];off=float(g[aa==0].norm())
    check((off>0)==(arm=='boundary') and (aa.gt(0).sum(-1)==96).all() and (s['ar'].gt(0).sum(-1)==48).all(),'Budget or STE')
    check(torch.equal(aa,weights(aux['scores'].detach(),False)),'Changed hard forward')
    a,b=local['z'].detach().chunk(2)
    ref=dec.signed_readout(a.cpu().numpy(),b.cpu().numpy(),(f.signs*F.softplus(f.factor)).detach().cpu().numpy(),f.prior.cpu().numpy())
    err=float(abs(both[:len(a)].detach().cpu().numpy()-ref).max());check(err<1.e-5,'Readout mismatch')
    return dict(blocked=True,minimum_grad=min(norms),outside=off,max_error=err)


def objective(p,h,raw,y,groups,arm,inspect):
    if arm=='original':return old.objective(p,h,raw,y,groups,'paired',True,inspect)
    s=state(h,raw,arm);b=branch(p.mod,h,s,arm)
    local,aux,z,both=b;f=h['field'];field=s['field']
    main=diag.dual.task(p.mod,field,y,f.prior)+diag.dual.task(p.mod,local,y,f.prior,field['z'].detach())
    end=z
    if arm=='private_lat':
        # As in the earlier lateral ablation, change only the final task loss, not its pair term.
        a2=z[:,2:4];lat=both[:,2:4].detach()+(a2-a2.detach())
        end=torch.cat((z[:,:2],lat,z[:,4:]),1)
        if inspect:
            grad=torch.autograd.grad(end[:,:4].sum(),local['z'],retain_graph=True)[0]
            check(torch.equal(lat,both[:,2:4]) and not grad[:,4:].any() and grad[:,:4].norm()>0,'Lateral bridge')
    final=4.*diag.dual.balanced(F.binary_cross_entropy_with_logits(end,y,reduction='none'))+.2*diag.dual.ranking(end,y,groups)
    terms,pairs=old.pair_terms(y,groups,field,local,z,aux,'paired')
    main=main+PLAN['weight'][0]*final+sum(w*t for w,t in zip(PLAN['weight'][1:],terms))
    return main,probe(h,s,b,arm) if inspect else {},pairs.detach()
