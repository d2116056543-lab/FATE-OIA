"""Role-conditioned FFN updates. The task head keeps its original paired objective."""
import copy
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from ci29_parent import check
import ci33_witness as old
import ci33_dual as dual

DEPTH=(6,7,10,11,12)
ARMS=('original','random','guided','sham','role')
# Exchange the closest-frequency mirror pair across polarities, never across owners.
SHAM=(14,17,19,20,22,23)
PLAN=dict(old.PLAN,depth=list(DEPTH),rank=6,per_role=2,sham=list(SHAM),adapt_at=779,
          sketch_batches=64,sketch_seed=901842,random_seed=721903,lr_b=.0005,wd_b=.01,
          spectral=.001,cap=1.,assist=.5,action_cap=2.,svd_epsilon=1.e-8,
          min_action=.757,min_tp=10,min_sham_tp=5,min_active_tp=5,min_reason=.505,
          min_reason_tp=0,min_tail=-.0015,min_raw_phi=-.0005)


def ranking_per_label(z,y,focus=None,groups=None):
    delta=z[:,None]-z[None,:];w=((y[:,None]>0)&(y[None,:]==0)).float()
    if groups is not None:
        d=delta.detach();w=w*(groups[:,None]!=groups[None,:])[:,:,None]*(1.+(d<=0).float())*(-d.abs()).exp()
    elif focus is not None:
        gap=focus[:,None]-focus[None,:];w=w*(-2*gap.abs()).exp()*(1.+(gap<=0).float())
    return (w*F.softplus(-delta)).sum((0,1))/w.sum((0,1)).clamp_min(1.e-6)


def losses(p,h,x,y,g):
    field,local,aux,z,_=old.predict(p.mod,h,x,'paired')
    return output_losses(p,h,field,local,aux,z,y,g)


def output_losses(p,h,field,local,aux,z,y,g):
    prior=h['field'].prior
    anchor=field['z'].detach()
    total=dual.task(p.mod,field,y,prior)+dual.task(p.mod,local,y,prior,anchor)
    bce=F.binary_cross_entropy_with_logits(z,y,reduction='none')
    total=total+old.PLAN['weight'][0]*(4.*dual.balanced(bce)+.2*dual.ranking(z,y,g))
    terms,counts=old.pair_terms(y,g,field,local,z,aux,'paired')
    total=total+sum(w*t for w,t in zip(old.PLAN['weight'][1:],terms))
    # Recover the exact 21 summands of the reason objective, including its pair loss.
    r=bce[:,4:].mean(0)+.05*ranking_per_label(z,y,groups=g)[4:]
    for pred,focus in [(field,None),(local,anchor)]:
        r=r+4*p.mod.addon.losses(pred,y,prior)[1][:,4:].mean(0)+.10*ranking_per_label(pred['z'],y,focus)[4:]
    t=y[:,4:];owner=old.mapping('paired',y.device)
    mask=(t[:,None]>0)&(t[None,:]==0)&(g[:,None]!=g[None,:])[:,:,None]&(y[:,None,owner]==y[None,:,owner])
    u=local['z'][:,4:];v=F.softplus(.5-(u[:,None]-u[None,:]));v=v/(1.+v/3.)
    pair=(v*mask).sum((0,1))/mask.float().sum((0,1)).clamp_min(1.e-6)
    r=(r+.2*pair)/21.
    return total,r,counts.detach(),terms[2],pair.mean()


def roles(r,sham=False):
    if not sham:return r[:15].sum(),r[15:].sum()
    restrict=r[[j-4 for j in SHAM]].sum()
    return r.sum()-restrict,restrict


def measure(p,h,x,y,g):
    total,r,_,pair,rebuilt=losses(p,h,x,y,g)
    torch.testing.assert_close(pair,rebuilt,rtol=2.e-6,atol=1.e-6)
    pi=h['field'].prior[4:];var=pi*(1.-pi);omega=(var.median()/var).sqrt().clamp(1.,4.)
    # Four VJPs suffice: the action term and sum of weighted reason terms are shared.
    weighted=r*omega
    return torch.stack((total-r.sum(),weighted.sum(),roles(weighted)[1],roles(weighted,True)[1]))


class Projection(nn.Module):
    def __init__(self,basis):
        super().__init__();self.register_buffer('A',basis.detach().contiguous())
        self.B=nn.Parameter(basis.new_zeros((len(DEPTH),384,6)))

    def delta(self,drop=None):
        b=self.B
        if drop is not None:
            x=b.new_ones(6);x[2*drop:2*drop+2]=0.;b=b*x
        with torch.autocast('cuda',enabled=False):return b@self.A

    @torch.no_grad()
    def bound(self):
        v=self.B.norm(dim=1,keepdim=True);self.B.div_((v/PLAN['cap']).clamp_min(1.))


@torch.no_grad()
def basis(mean,second):
    check(mean.shape==second.shape==(2,3,5,384,1536),'Statistic shape')
    u=mean/(second-mean.square()).clamp_min(0.).add(PLAN['svd_epsilon']).sqrt()
    # Factorize GG^T instead of materializing a 1536x1536 projector. Orthogonalize twice.
    q=None;peaks=[]
    for j in range(3):
        v=u[:,j].double()
        if q is not None:v=v-(v@q.transpose(-2,-1))@q
        d,c=torch.linalg.eigh(v@v.transpose(-2,-1));check((d[...,-2]>0).all(),'Degenerate gradient basis')
        a=c[...,-2:].transpose(-2,-1)@v
        if q is not None:a=a-(a@q.transpose(-2,-1))@q
        a=torch.linalg.qr(a.transpose(-2,-1),mode='reduced')[0].transpose(-2,-1)
        q=a if q is None else torch.cat((q,a),dim=-2)
        peaks.append((d[...,-2:].sum(-1)/d.sum(-1)).tolist())
    gen=torch.Generator(device='cpu').manual_seed(PLAN['random_seed'])
    rnd=torch.linalg.qr(torch.randn(5,1536,6,generator=gen,dtype=torch.float64))[0].transpose(1,2).to(q)
    all_a=torch.cat((q,rnd[None])).float();err=(all_a@all_a.transpose(-2,-1)-torch.eye(6,device=q.device)).norm(dim=(-2,-1))
    check(err.max()<1.e-5,'Non-orthogonal basis')
    return all_a,dict(max_error=err.max().item(),fraction=peaks)


def project(u,v,c):
    dot=(u*v).sum((1,2),keepdim=True);n=v.square().sum((1,2),keepdim=True)
    u=u-dot.clamp_max(0.)/n.clamp_min(1.e-30)*v
    scale=(c*n.sqrt()/u.norm(dim=(1,2),keepdim=True).clamp_min(1.e-20)).clamp_max(1.)
    return torch.where(n>0,u*scale,u if c>1. else torch.zeros_like(u))


def route(gs,gr,ga):
    s,r,a=slice(0,2),slice(2,4),slice(4,6)
    return torch.cat((gs[:,:,s]+project(ga[:,:,s],gs[:,:,s],PLAN['assist']),
                      gr[:,:,r]+project(ga[:,:,r],gr[:,:,r],PLAN['assist']),
                      project(ga[:,:,a],(gs+gr)[:,:,a],PLAN['action_cap'])),2)


def spectrum(b):
    gram=b.transpose(1,2)@b;eye=torch.eye(6,device=b.device,dtype=b.dtype)
    return (4*PLAN['spectral'])*b@(gram-gram.diagonal(dim1=1,dim2=2).mean(1)[:,None,None]*eye)


@torch.no_grad()
def prefix(p,image):
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=image.is_cuda):
        h=p.backbone.prepare(image)
        for j in range(5):
            h=p.backbone.blocks[j](h)
            if j==2:low=p.backbone.norm(h)[:,5:]
    return h,low


def trunk(p,ctx,delta=None,merged=None,recompute=True):
    h,low=ctx;levels=[low];blocks=p.backbone.blocks if merged is None else merged
    def block(x,d,module):
        if d is None:return module(x)
        weight=module.mlp.fc2.weight+d
        return torch.func.functional_call(module,{'mlp.fc2.weight':weight},(x,))
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=h.is_cuda,cache_enabled=False):
        for i in range(6,13):
            b=blocks[i-1];d=delta[DEPTH.index(i)] if delta is not None and i in DEPTH else None
            if recompute and torch.is_grad_enabled() and delta is not None and i in (7,8,9,11):
                h=checkpoint(block,h,d,b,use_reentrant=False,preserve_rng_state=False)
            else:h=block(h,d,b)
            if i in (7,12):levels.append(p.backbone.norm(h)[:,5:])
    return p.mod.source.reducer(torch.stack(levels,1)).float()


@torch.no_grad()
def merge(p,adapter):
    blocks=copy.deepcopy(p.backbone.blocks)
    for i,d in zip(DEPTH,adapter.delta()):blocks[i-1].mlp.fc2.weight.add_(d)
    return blocks.eval()
