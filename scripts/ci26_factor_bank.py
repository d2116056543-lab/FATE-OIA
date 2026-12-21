"""RGB-side, pre-nomination factor experiment. Frozen task tensors are never edited."""
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


GROUPS = ((0,3),(3,9),(9,12),(12,15),(15,18),(18,21))
TARGET = (0,1,2,3,2,3)
POLARITY = (1,1,1,1,-1,-1)
OWNER = tuple(k for k,(lo,hi) in enumerate(GROUPS) for j in range(lo,hi))


def conditional_donors(y, sources, seed):
    """Shuffle subtype labels only within full action state and an active group."""
    y = np.asarray(y, dtype=np.int64)
    if y.shape != (len(sources),25) or not np.isin(y, [0,1]).all():
        raise ValueError('Misaligned labels')
    src = np.asarray(sources)
    rng = np.random.default_rng(seed)
    code = y[:, :4] @ (1 << np.arange(4))
    dest = y[:, 4:].copy()
    use = np.zeros((len(y),6),dtype=bool)
    for k,(lo,hi) in enumerate(GROUPS):
        active = y[:,4+lo:4+hi].any(1)
        for state in np.unique(code[active]):
            ix = rng.permutation(np.flatnonzero(active & (code==state)))
            keys, inv, count = np.unique(src[ix],return_counts=True,return_inverse=True)
            gap = int(count.max())
            if 2*gap > len(ix):
                continue
            ix = ix[np.argsort(rng.permutation(len(keys))[inv],kind='stable')]
            other = np.roll(ix, rng.integers(gap,len(ix)-gap+1))
            if (src[ix] == src[other]).any() or (code[ix] != code[other]).any():
                raise ValueError('Source or action mismatch')
            dest[ix,lo:hi] = y[other,4+lo:4+hi]
            use[ix,k] = True
    if not np.array_equal(y[:,4:].sum(0),dest.sum(0)):
        raise ValueError('Subtype proportions changed')
    return dest, use


def group_targets(y):
    return torch.stack([y[:,4+lo:4+hi].amax(1) for lo,hi in GROUPS],1)


def typed_loss(scores, y, valid):
    terms = []
    for k,(lo,hi) in enumerate(GROUPS):
        target = y[:,lo:hi]
        target = target / target.sum(-1,keepdim=True).clamp_min(1)
        terms.append(-(target*scores[:,lo:hi].log_softmax(1)).sum(1))
    return (valid*torch.stack(terms,1)).sum()/valid.sum().clamp_min(1)


def rivals(y, z):
    # One competing action state per question. Preserve action count if possible.
    bits = ((torch.arange(16, device=y.device)[:,None] >> torch.arange(4,device=y.device)) & 1).float()
    true = (y[:,:4].long() << torch.arange(4,device=y.device)).sum(1)
    support = bits.sum(1)[None,None,:] == y[:,:4].sum(1)[:,None,None]
    changed = bits[None,:,list(TARGET)].transpose(1,2) != y[:,list(TARGET),None]
    hamming = (bits[None] != y[:,None,:4]).sum(2)
    use = torch.where((support & changed).any(-1,keepdim=True),support & changed,
                      changed & (hamming[:,None]==1))
    likelihood = z[:,:4].detach() @ bits.T
    alt = likelihood[:,None].masked_fill(~use,-torch.inf).argmax(-1)
    return true[:,None].expand_as(alt),alt


def state_margin(h, ids):
    pos,neg = ids
    pick = lambda ix: h.gather(2,ix[...,None]).squeeze(2)
    return pick(pos)-pick(neg)


def marginal(d, base, bits):
    # Each factor can change its own action only, even with a joint state decoder.
    idx = (bits.long() << torch.arange(4,device=d.device)).sum(1)
    present = bits[:,list(TARGET)].bool().T
    if not (present.any(1) & (~present).any(1)).all():
        raise ValueError('One-sided decoder support')
    def score(x):
        return (x.masked_fill(~present,-torch.inf).logsumexp(-1)
                - x.masked_fill(present,-torch.inf).logsumexp(-1))
    frozen = base.detach().double()[:,None]
    return (score(frozen+.75*d[:,:,idx].double().tanh())-score(frozen)).float()


class Factors(nn.Module):
    def __init__(self, dim=384, width=48):
        super().__init__()
        self.proj = nn.Parameter(torch.randn(3,dim,width)/math.sqrt(dim))
        self.query = nn.Parameter(torch.randn(3,6,width))
        self.mix = nn.Parameter(torch.zeros(6,width))
        self.group = nn.Parameter(torch.randn(6,width)/math.sqrt(width))
        self.types = nn.Parameter(torch.randn(21,width)/math.sqrt(width))
        self.combo = nn.Parameter(torch.zeros(6,width,16))
        self.reason = nn.Parameter(torch.zeros(21,width))

    def spatial(self, raw):
        # Dense factor maps are deliberately charged as extra work in this probe.
        if raw.ndim != 4 or raw.shape[1:3] != (3,3600):
            raise ValueError('Expected three 45 by 80 DINO fields')
        v = torch.einsum('blnd,ldh->blnh',raw.detach().float(),self.proj)
        v = F.layer_norm(v,(v.size(-1),))
        score = torch.einsum('blnh,lkh->blkn',v,self.query)/math.sqrt(v.size(-1))
        alpha = score.softmax(-1)
        token = torch.einsum('blkn,blnh->blkh',alpha,v)
        gate = (token*self.mix).sum(-1).softmax(1)
        pooled = (token*gate[...,None]).sum(1)
        # Compare geometric means in log space. Each pole occupies its own block.
        avg = score.detach().mean(1).reshape(len(v),6,9,5,16,5)
        inside = avg[:,:,:,1:4,:,1:4].permute(0,1,2,4,3,5).reshape(len(v),6,144,9)
        hi, lo = inside.amax(-1), inside.amin(-1)
        plus = hi.argmax(-1)
        minus = lo.masked_fill(F.one_hot(plus,144).bool(),torch.inf).argmin(-1)
        centers = torch.stack((plus,minus),-1)
        offset = torch.stack((inside.argmax(-1),inside.argmin(-1)),-1).gather(2,centers[:,:,None]).squeeze(2)
        sites = (centers//16*5+1+offset//3)*80 + centers%16*5+1+offset%3
        return v,gate,pooled,centers,sites

    def read(self, values, gate, sites, source=None):
        center = sites[...,None]+sites.new_tensor([0,-1,1,-80,80])
        row = torch.arange(len(values),device=sites.device)[:,None] if source is None else source
        layers = torch.arange(3,device=sites.device)
        x = values[row[:,:,None,None,None],layers[None,None,None,:,None],center[:,:,:,None,:]].mean(-2)
        f = (x*gate.transpose(1,2)[:,:,None,:,None]).sum(3)
        return (f[:,:,0]-f[:,:,1])/math.sqrt(2)

    def heads(self, f):
        # Only the group and optional within-group objective train the visual factor bank.
        x = F.layer_norm(f,(f.size(-1),))
        typed = x[:,list(OWNER)]
        return dict(group=(x*self.group).sum(-1),types=(typed*self.types).sum(-1),
                    state=torch.einsum('bkh,khs->bks',x.detach(),self.combo),
                    reason=(typed.detach()*self.reason).sum(-1))


def losses(out, y, z, m, fine, valid, scale):
    real,sham,donor,pool = [out[k] for k in ('live','sham','donor','pool')]
    group = group_targets(y)
    pooled = F.binary_cross_entropy_with_logits(pool['group'],group,pos_weight=scale)
    local = F.softplus(-(2*group-1)*(real['group']-sham['group'].detach())).mean()
    typed = typed_loss(pool['types'],fine,valid) + typed_loss(real['types'],fine,valid)
    ids = rivals(y,z)
    a = state_margin(real['state'],ids)
    r = real['reason']
    miss = (y[:,list(TARGET)] > 0) & (m[:,list(TARGET)] < 0)
    need = torch.where(miss,-m[:,list(TARGET)].clamp(-1.5,0),0.)
    action, reason = [], []
    for ctrl in (sham,donor):
        gap = a-state_margin(ctrl['state'],ids).detach()
        action.append((F.softplus(-gap)+miss*F.softplus(need-gap)).mean())
        dr = r-ctrl['reason'].detach()
        reason.append(F.softplus(-(2*y[:,4:]-1)*dr).mean())
    return dict(group=pooled,local=local,typed=typed,action=sum(action)*.5,reason=sum(reason)*.5)
