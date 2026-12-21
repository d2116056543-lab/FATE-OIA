"""Deployment-marginal residual fields. No task targets are consumed by forward()."""
import math
import torch
from torch import nn
import torch.nn.functional as F
from ci26_factor_bank import TARGET, OWNER, GROUPS
from ci26_locus_trial import matched
from fate_oia.engine.ci26_deploy import deploy


def split_cells(raw,center,offset):
    # The address sees 20 outer positions, not any of the five purchased positions.
    cross = offset.to(raw.device)
    offsets = torch.arange(-2,3,device=raw.device)
    block = (offsets[:,None]*80+offsets[None,:]).flatten()
    shell = block[(block[:,None]!=cross).all(1)]
    if len(shell)!=20:
        raise ValueError('Invalid footprint')
    x = raw.detach()[:,:,center[:,None]+shell].float().mean(3)
    return x.permute(0,2,1,3).contiguous()


def detail_at(raw,sites,offset,source=None):
    row = torch.arange(len(raw),device=sites.device)[:,None] if source is None else source
    layers = torch.arange(3,device=sites.device)
    x = raw[row[:,:,None,None,None],layers[None,None,None,:,None],sites[...,None,None]+offset]
    return x.float().mean(-2)


def context(s,z,projection):
    v = F.layer_norm(s['nodes'][:,:4].detach().float(),(projection.size(0),))
    return torch.cat([(v@projection).flatten(1),z[:,:4].clamp(-8,8)],1)


class RidgeMap:
    """Stream sufficient statistics, never store per-image fields or fit on test."""
    def __init__(self):
        self.xx = self.xy = None
        self.n = 0

    @torch.no_grad()
    def add(self,x,y):
        a = torch.cat((torch.ones_like(x[:,:1]),x),1)
        b = y.flatten(1)
        if self.xx is None:
            self.xx = a.new_zeros(a.size(1),a.size(1))
            self.xy = a.new_zeros(a.size(1),b.size(1))
            self.shape = y.shape[1:]
        self.xx.addmm_(a.T,a)
        self.xy.addmm_(a.T,b)
        self.n += len(a)

    @torch.no_grad()
    def solve(self):
        a = self.xx.double()
        var = (a.diag()-a[0].square()/self.n).clamp_min(1.e-6)
        var[0] = 0
        inv = torch.linalg.inv(a+.1*var.diag()).float()
        self.coef = inv@self.xy
        if not torch.isfinite(self.coef).all():
            raise RuntimeError('Nonfinite conditional projection')
        self.xy = None

    def predict(self,x):
        return (torch.cat((torch.ones_like(x[:,:1]),x),1)@self.coef).reshape(len(x),*self.shape)


def shift(s,dep,raw_delta):
    # Start at the uncalibrated original, apply its deployment transform exactly once.
    n = len(raw_delta)
    a = torch.tensor(TARGET,device=raw_delta.device)
    src = s['original'][:,None,:].expand(n,6,25).clone()
    src[:,:,:4] += raw_delta[...,None]*F.one_hot(a,4)
    flip = s['flip'][:,None].expand(n,6,4).flatten(0,1)
    p = deploy(src.flatten(0,1),flip,dep).reshape(n,6,25)[:,torch.arange(6,device=a.device),a]
    q = s['p0'][:,a]
    logit = lambda t: torch.logit(t.double().clamp(1.e-12,1-1.e-12))
    return (logit(p)-logit(q)).float().clamp(-1.5,1.5).masked_fill((q==0)|(q==1),0.)


class Field(nn.Module):
    def __init__(self,dim=384,width=32):
        super().__init__()
        self.proj = nn.Parameter(torch.randn(3,dim,width)/math.sqrt(dim))
        self.query = nn.Parameter(torch.randn(6,width)/math.sqrt(width))
        self.mix = nn.Parameter(torch.zeros(6,3))
        self.action = nn.Parameter(.01*torch.randn(6,width))
        self.reason = nn.Parameter(.01*torch.randn(21,width))

    def address(self,outer,attention,hint):
        v = torch.einsum('bnld,ldh->bnlh',outer,self.proj)
        gate = self.mix.softmax(-1)
        x = torch.einsum('bnlh,kl->bknh',v,gate)
        rms = x.square().mean(-1).add(1.e-6).sqrt()
        novelty = (rms / rms.mean(-1,keepdim=True).clamp_min(1.e-5)).clamp(.1,4.)
        blind = 1/(1+attention[:,None].clamp_min(0))
        signed = (F.layer_norm(x,(x.size(-1),))*self.query[None,:,None]).sum(-1)
        anchor = (.25+.75*blind)*novelty
        score = torch.stack((signed,-signed),2) + anchor.log()[:,:,None]+.25*hint
        a = score[:,:,0].argmax(-1)
        forbidden = F.one_hot(a,144).bool()
        b = score[:,:,1].masked_fill(forbidden,-torch.inf).argmax(-1)
        cells = torch.stack((a,b),-1)
        prob = torch.stack([score[:,:,0].softmax(-1),score[:,:,1].masked_fill(forbidden,-torch.inf).softmax(-1)],2)
        return cells,prob,gate,anchor,score

    def project(self,x,gate):
        v = torch.einsum('bkpld,ldh->bkplh',x,self.proj)
        w = (v*gate[None,:,None,:,None]).sum(-2)
        return (w[:,:,0]-w[:,:,1])/math.sqrt(2)

    def heads(self,h,s,dep):
        h = F.layer_norm(h,(h.size(-1),))
        a = shift(s,dep,1.5*(h*self.action).sum(-1).tanh())
        r = 1.5*(h[:,list(OWNER)]*self.reason).sum(-1).tanh()
        return torch.cat((a,r),1)

    def forward(self,s,dep,reader,outer,mu,att,hint,salts,donors,ste=True):
        cells,soft,gate,anchor,score = self.address(outer,att,hint)
        sites = reader.center[cells]
        other,_ = matched(cells,sites,reader.center,salts)
        row = torch.arange(len(outer),device=sites.device)[:,None,None]
        def read(ix,source=None):
            actual = detail_at(s['raw'],reader.center[ix],reader.offset,source)
            used = row if source is None else source[...,None]
            return actual-mu[used,ix]
        actual = read(cells)
        if self.training and ste:
            # Same hard forward pass as deployment. Only the backward path uses a soft address.
            grid = reader.center[None,:,None].expand(len(actual),-1,-1)
            all_values = detail_at(s['raw'],grid,reader.offset).squeeze(2)-mu
            proxy = torch.einsum('bkpn,bnld->bkpld',soft,all_values)
            actual = actual+(proxy-proxy.detach())
        h = self.project(actual,gate)
        out = dict(live=self.heads(h,s,dep))
        with torch.no_grad():
            for k,val in [('sham',read(other)),('donor',read(cells,donors))]:
                out[k] = self.heads(self.project(val,gate),s,dep)
            if not self.training:
                opposite = cells[:,[1,0,3,2,5,4]]
                out['swap'] = self.heads(self.project(read(opposite),gate),s,dep)
                out['pool'] = self.heads(self.project(outer[row,cells],gate),s,dep)
        # Ranking metadata contains neither detail vectors nor post-read logits.
        strength = score.gather(-1,cells[...,None]).squeeze(-1).mean(2)
        energy = anchor.gather(-1,cells).mean(2)
        return out,cells,torch.stack([strength,energy],2)


def loss(out,y,z,m):
    j = list(TARGET)+list(range(4,25))
    y,z,m = y[:,j],z[:,j].detach(),m[:,j].detach()
    sign = 2*y-1
    d = out['live']
    rank = sum(F.softplus(-sign*(d-out[k].detach())) for k in ['sham','donor'])/2
    exposure = .2+(-m.abs()).exp()
    bce = F.binary_cross_entropy_with_logits(z+d,y,reduction='none')
    def split(a):
        return torch.stack([(a[:,sl]*exposure[:,sl]).sum()/exposure[:,sl].sum() for sl in (slice(6),slice(6,None))])
    return split(rank),split(bce)
