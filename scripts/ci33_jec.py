"""Train image-conditioned pair energies and separate cause ranking from action compensation."""
import copy
import torch
from torch import nn
from torch.nn import functional as F
import ci33_witness as old
import ci33_increment as routing
import ci33_dual as dual
from ci29_parent import check
from ci33_dpr import rotate

ARMS = ('original','pair','aligned','sham','project','joint','select','permuted')
PAIRS = ((0,1),(0,2),(0,3),(1,2),(1,3),(2,3))
TIE = (0,1,1,2,2,3)
WRONG = (5,3,4,1,2,0)
PROTECT = ('project','joint','sham','select','permuted')
PLAN = dict(parent=old.PLAN, arms=list(ARMS), order=[list(p) for p in PAIRS], tie=list(TIE),
            wrong=list(WRONG), cap=.5, project=list(PROTECT), epsilon=1.e-8, first_active=390,
            train_alignment='final and action pair term only; select lateral unreported only',
            static='mean pair coupling on 1312 calibration images, two views separately',
            primary=['joint','select'], comparison=['sham','permuted'], selection='fixed epoch 4')


def build(ref):
    nets = nn.ModuleDict({k:copy.deepcopy(ref) for k in ARMS})
    for arm,h in nets.items():
        if arm not in ('original','project'):
            m=h['detail']; m.pair_w=nn.Parameter(m.aout.new_zeros((4,128)))
    return nets


def basis(states,prior):
    centered = states-prior[:4]
    return torch.stack([centered[:,i]*centered[:,j] for i,j in PAIRS],1)


def coupling(e,w,sham=False):
    pair = torch.stack([e[:,i]*e[:,j] for i,j in PAIRS],1)
    u = .5*torch.tanh((pair*w[list(TIE)]).sum(-1))
    return u[:,list(WRONG)] if sham else u


def marginal(mod,f,energy,r):
    return torch.cat((mod.addon.marginal(energy,f.states),r),1)


def read(mod,h,s,arm,mode='live'):
    m,f=h['detail'],h['field']; c=s['c']
    if mode=='no_cond': c=torch.zeros_like(c)
    if mode=='misroute':
        roles=torch.cat((m.role[0](s['hr'][:,:15]),m.role[1](s['hr'][:,15:])),1)
        c=F.one_hot(old.mapping('wrong',c.device),4).float().T@(roles*s['r'].detach().sigmoid().unsqueeze(-1))
    q = s['live'] if mode in ('live','no_visual') else s['static'] if mode=='static' else routing.norm(m.aq+m.cond(c))
    visual,aa=old.read(q,s['k'],s['v'],96)
    if mode=='no_visual': visual=torch.zeros_like(visual)
    direct=m.path[0](visual)
    u=direct+m.path[1](c)+m.path[2](visual*m.path[3](c).tanh())
    e=F.gelu(routing.norm(u)); da=(e*m.aout).sum(-1)
    raw=s['energy']+da@f.states.T
    j=coupling(e,m.pair_w,arm=='sham') if hasattr(m,'pair_w') else da.new_zeros((len(da),6))
    en=raw+j@basis(f.states,f.prior).T if hasattr(m,'pair_w') else raw
    local=dict(energy=en,z=marginal(mod,f,en,s['r']))
    aux=dict(c=c,h=visual,disc=(F.gelu(routing.norm(direct))*m.aout).sum(-1),hr=s['hr'],ar=s['ar'],
             aa=aa,j=j,unary=raw)
    return local,aux


def aligned(a,dep,y,arm):
    if arm in ('original','pair','project'):
        return a, torch.zeros_like(a,dtype=torch.bool)
    mask=torch.ones_like(a,dtype=torch.bool)
    if arm in ('select','permuted'):
        # Only the training objective knows report status. No annotation enters read().
        mask[:,:2]=False
        mask[:,2:4]=~y[:,13:].reshape(-1,2,2,3).bool().any(3).any(1)
        if arm=='permuted':mask=rotate(mask.float(),y[:,:4]).bool()
    return torch.where(mask,dep.detach()+(a-a.detach()),a),mask


def split_reason(p,field,local,prior,end,y,g,term):
    # Reuse the exact parent coefficients. Detached action columns contribute constants only.
    def ronly(z):return torch.cat((z[:,:4].detach(),z[:,4:]),1)
    q=ronly(end)
    value=.5*(4*dual.balanced(F.binary_cross_entropy_with_logits(q,y,reduction='none'))+.2*dual.ranking(q,y,g))
    for out,focus in [(field,None),(local,field['z'].detach())]:
        loss=p.mod.addon.losses(out,y,prior)[1][:,4:]
        value=value+4*loss.mean()+.2*p.mod.exchange.ranking(ronly(out['z']),y,focus)
    return value+old.PLAN['weight'][3]*term


def protect(a,r):
    dot=(a*r).sum(); rr=r.square().sum(); aa=a.square().sum()
    correction=-dot.clamp_max(0.)/(rr+PLAN['epsilon'])*r
    return correction,torch.stack((dot/(aa*rr).sqrt().clamp_min(1.e-20), (dot<0).float(),
                                  correction.norm()/a.norm().clamp_min(1.e-12),dot,(r*(a+correction)).sum()))


def objective(p,h,raw,y,g,k,active,probe):
    if not active or k=='original':
        loss,info,counts=old.objective(p,h,raw,y,g,'paired',active,probe and active)
        if not active and probe:info={'active':False,'loss':float(loss.detach())}
        if active:counts=torch.cat((counts,counts.new_zeros(7)))
        return loss,info,counts
    f,m=h['field'],h['detail']; s=routing.extract(p.mod,h,raw,False)
    local,aux=read(p.mod,h,s,k); q=local['z']; dep=dual.joint(h,q,None)
    act,mask=aligned(old.action_mix(q[:,:4]),dep[:,:4],y,k)
    end=torch.cat((act,dep[:,4:]),1)
    base=dual.task(p.mod,s['field'],y,f.prior)+dual.task(p.mod,local,y,f.prior,s['field']['z'].detach())
    final=4.*dual.balanced(F.binary_cross_entropy_with_logits(end,y,reduction='none'))+.2*dual.ranking(end,y,g)
    terms,counts=old.pair_terms(y,g,s['field'],local,end,aux,'paired')
    total=base+.5*final+sum(w*t for w,t in zip(old.PLAN['weight'][1:],terms))
    shared=[m.kv.weight,m.pos.weight,m.rq.weight,m.rq.bias]
    stats=q.new_zeros(5); norm=q.new_zeros(())
    if k in PROTECT or k=='aligned' or probe:
        def grad(v):
            return torch.cat([x.flatten() for x in torch.autograd.grad(v,shared,retain_graph=True)]).detach()
        r=grad(split_reason(p,s['field'],local,f.prior,end,y,g,terms[2])); a=grad(total)-r
        correction,stats=protect(a,r)
        if k in PROTECT:
            flat=torch.cat([x.flatten() for x in shared])
            total=total+((flat-flat.detach())*correction).sum()
            norm=correction.norm()
    ledger=torch.cat((counts,stats,q.new_tensor([1.]),mask.float().mean().reshape(1)))
    info={}
    if probe:
        leak=torch.autograd.grad(act.sum(),q,retain_graph=True)[0][:,4:].abs().max()
        check(float(leak)==0. and torch.isfinite(ledger).all(),'Terminal derivative or ledger')
        check(torch.equal(act[mask],dep[:,:4][mask]),'Signed forward mismatch')
        jgrad=torch.autograd.grad(total,m.pair_w,retain_graph=True)[0].norm() if hasattr(m,'pair_w') else q.new_zeros(())
        info=dict(cosine=float(stats[0]),conflict=float(stats[1]),relative=float(stats[2]),before=float(stats[3]),
                  after=float(stats[4]),applied_norm=float(norm),fraction=float(mask.float().mean()),
                  terminal=float(leak),coupling=float(aux['j'].abs().mean()),pair_grad=float(jgrad))
    return total,info,ledger.detach()
