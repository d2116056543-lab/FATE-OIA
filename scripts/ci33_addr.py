"""Compare context-specific and repeated-supervision predicate addresses on frozen image values."""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ci29_parent import check


HEADS=['raw','swap','pair','drop','marginal','joint','residual','exchange']
PLAN=dict(seed=330721,epochs=1,steps=389,batch=30,lr=.003,wd=.01,layer=7,drop=16,drop_prob=.5,
          heads=HEADS,primary='drop',channels=list(range(15,21)),top=48,budget=96,amp=.08,mirror=.25,
          fit=11646,screen=1312,outer=3124,uses_development=False,feature_cache=False,
          controls=['raw','swap','pair','marginal','joint','residual','exchange','shuffle','reverse','constant'])
SWAP=[3,4,5,0,1,2]


def decompose(labels):
    a=labels[:,:4].astype(float);r=labels[:,19:25].astype(float);x=np.c_[np.ones(len(a)),a]
    code=(a@(1<<np.arange(4))).astype(int);v=np.eye(16)[code];counts=v.sum(0)
    check(counts.min()>0,'Empty joint state');mu=v@((v.T@r)/counts[:,None]);marg=x@np.linalg.lstsq(x,r,rcond=None)[0]
    joint=mu-marg;within=r-mu
    np.testing.assert_allclose(x.T@joint,0,atol=1.e-7);np.testing.assert_allclose(v.T@within,0,atol=1.e-7)
    np.testing.assert_allclose(marg+joint+within,r,rtol=0,atol=1.e-12)
    stats=dict(counts=counts.tolist(),marginal_share=(marg.var(0)/mu.var(0)).tolist(),
               joint_fraction=(joint.var(0)/r.var(0)).tolist(),within_fraction=(within.var(0)/r.var(0)).tolist())
    def scaled(x):return (x-x.mean(0))/np.maximum(x.std(0),1.e-5)
    return np.stack([scaled(x) for x in [marg,joint,within]],1),stats


def donors(labels,groups,seed):
    check(np.isin(labels,[0,1]).all() and len(groups)==len(labels),'Invalid donor data')
    codes=labels[:,:4].astype(np.int64)@(1<<np.arange(4));rng=np.random.RandomState(seed);out=np.arange(len(codes))
    for key in np.unique(codes):
        ix=np.flatnonzero(codes==key);keys,pos,c=np.unique(groups[ix],return_inverse=True,return_counts=True)
        bound=int(c.max());check(2*bound<=len(ix),'Insufficient donors')
        ix=ix[np.argsort(rng.permutation(len(keys))[pos.reshape(-1)],kind='stable')]
        out[ix]=np.roll(ix,rng.randint(bound,len(ix)-bound+1))
    check(not (groups[out]==groups).any() and len(set(out))==len(out),'Donor leakage')
    np.testing.assert_array_equal(labels[out,:4],labels[:,:4]);return out


class Heads(nn.Module):
    def __init__(self):
        super().__init__();self.weight=nn.Parameter((.002*torch.randn(6,384)).repeat(len(HEADS),1));self.bias=nn.Parameter(torch.zeros(len(HEADS)*6))

    def forward(self,x):
        return F.linear(x,self.weight,self.bias).unflatten(-1,(len(HEADS),6)).permute(0,2,3,1).contiguous()


def train_loss(probe,x,y,other,parts,groups,balance,step):
    logits=probe(x);n=len(y);scores=logits.topk(64,-1).values;top=scores[...,:48].mean(-1)
    rng=torch.Generator().manual_seed(5460+step);drop=(torch.rand(n,6,generator=rng)<.5).to(x.device)
    drop=torch.cat([drop,drop[:,SWAP]])
    def aug(a):return torch.cat([a,a[...,SWAP]],0)
    target=aug(y[:,19:]);sham=aug(other[:,19:]);terms=[]
    for j,t in [(0,target),(1,sham)]:terms.append(F.binary_cross_entropy_with_logits(top[:,j],t,pos_weight=balance))
    # Exact four-action equality, not just equality of the owner bit. Groups travel with both views.
    actions=torch.cat([y[:,:4],y[:,[0,1,3,2]]]);gid=groups.repeat(2)
    valid=(actions[:,None]==actions[None,:]).all(-1)&(gid[:,None]!=gid[None,:])
    def rank(z,t):
        pairs=valid[...,None]&(t[:,None]>t[None,:]);cnt=pairs.sum((0,1))
        risk=(F.softplus(.5-z[:,None]+z[None,:])*pairs).sum((0,1))/cnt.clamp_min(1)
        return risk.sum()/(cnt>0).sum().clamp_min(1),cnt
    loss,counts=rank(top[:,2],target);terms.append(loss)
    def masked(j):return torch.where(drop,scores[:,j,:,16:].mean(-1),top[:,j])
    terms.append(rank(masked(3),target)[0]);values=aug(parts)
    for j in range(3):terms.append(F.smooth_l1_loss(top[:,4+j],values[:,j]))
    terms.append(rank(masked(7),sham)[0]);return torch.stack(terms),counts


def attention(score):
    v,ix=score.topk(96,-1);return torch.zeros_like(score).scatter_(2,ix,v.softmax(-1))


def shifts(maps,idx):
    # Normalize all maps per image before aggregation. Fixed budget includes the original 96 positions.
    m=(maps-maps.mean(-1,keepdim=True))/maps.std(-1,unbiased=False,keepdim=True).clamp_min(1.e-5)
    side=m.unflatten(2,(2,3));a=side.mean(3);peak=side.topk(64,-1).values
    gap=(peak[...,:48].mean(-1)-peak[...,16:].mean(-1)).mean(-1)
    rho=torch.sigmoid(1.-5.*gap);z=.08*rho[...,None]*a
    for j,k in enumerate(HEADS):yield k,z[:,j]
    # Cell-major reflection must map the 16 horizontal cells AND the 5 local columns.
    pi=torch.arange(3600,device=maps.device).reshape(9,16,5,5).flip((1,3)).flatten()
    perm=torch.stack([torch.randperm(3600,generator=torch.Generator().manual_seed(30102+int(i))) for i in idx]).to(maps.device)
    order=torch.cat([perm,pi[perm[:,pi]]]);primary=z[:,3]
    yield 'shuffle',primary.gather(2,order[:,None].expand(-1,2,-1))
    yield 'reverse',-primary
    yield 'constant',.04*a[:,3]


@torch.no_grad()
def intervene(p,head,probe,raw,idx,old):
    f=head['field'];detail=head['detail'];field,local,aux,_,_=old.predict(p.mod,head,raw,'paired')
    k,v=detail.kv(raw.flatten(1,2)).chunk(2,-1);d=k.shape[-1];k=F.layer_norm(k+detail.pos(f.geo),(d,))
    v=F.layer_norm(v,(d,));v=v-v.mean(1,keepdim=True);c=aux['c'];qa=F.layer_norm(detail.aq+detail.cond(c),(d,))
    unscaled=qa@k.transpose(1,2)/math.sqrt(d);before=attention(unscaled);check(torch.equal(before,aux['aa']),'Original read')
    def output(w):
        h=w@v;u=detail.path[0](h)+detail.path[1](c)+detail.path[2](h*detail.path[3](c).tanh())
        da=(F.gelu(F.layer_norm(u,(d,)))*detail.aout).sum(-1)
        return p.mod.addon.marginal(field['energy']+da@f.states.T,f.states)
    check(torch.equal(output(before),local['z'][:,:4]),'Changed classifier')
    maps=probe(raw.flatten(1,2)[:,:,384:768]);top=maps.topk(48,-1).values.mean(-1)
    focus=maps[:,3].unflatten(1,(2,3)).mean(2).topk(96,-1).indices
    overlap=(before[:,2:].gather(2,focus)>0).float().mean(-1)
    result=dict(views=local['z'],probe=top,overlap=overlap)
    result['field']=field['z']
    h=before@v
    variance=((before@v.square().sum(-1,keepdim=True)).squeeze(-1)-h.square().sum(-1)).clamp_min(0.)
    result['geometry']=torch.stack([variance,h.norm(dim=-1),c.norm(dim=-1),
        F.cosine_similarity(h,c,dim=-1),before.square().sum(-1)],-1)
    # Attribute diagnostics to the relevant support and restriction predicates only.
    r=local['z'][:,4:];ar=aux['ar'];hr=aux['hr'];role=[]
    for low in (9,15):
        pred=r[:,low:low+6].reshape(len(r),2,3).sigmoid()
        vec=hr[:,low:low+6].reshape(len(r),2,3,d)
        att=ar[:,low:low+6].reshape(len(r),2,3,-1)
        weights=pred/(pred.sum(-1,keepdim=True)+1.e-8)
        share=(att*(before[:,2:,None,:]>0)).sum(-1)
        role.extend([pred.amax(-1),pred.sum(-1),(weights*share).sum(-1),
            (weights*F.cosine_similarity(h[:,2:,None,:],vec,dim=-1)).sum(-1)])
    result['role']=torch.stack(role,-1)
    # Save per-side diagnostics, not feature maps. Compare changing weights on existing support
    # to replacing positions; both keep the original value function and 96 reads.
    old_ix=unscaled[:,2:].topk(96,-1).indices
    result['alignment']=(aux['aa'][:,2:] * maps[:,3].unflatten(1,(2,3)).mean(2)).sum(-1)
    for name,shift in shifts(maps,idx):
        w=before.clone();w[:,2:]=attention(unscaled[:,2:]+shift)
        check(torch.all((w>0).sum(-1)==96),'Read count');tv=.5*(w[:,2:]-before[:,2:]).abs().sum(-1)
        common=((w[:,2:]>0)&(before[:,2:]>0)).sum(-1)/96
        result[name]=torch.stack([output(w)[:,2:],tv,common],-1)
        if name=='drop':
            q=unscaled[:,2:]+shift
            v0=before.clone();v0[:,2:]=torch.zeros_like(shift).scatter_(2,old_ix,q.gather(2,old_ix).softmax(-1))
            result['fixed_support']=output(v0)[:,2:]
            result['magnitude']=shift.std(-1,unbiased=False)
            result['value_shift']=((w[:,2:]-before[:,2:])@v).norm(dim=-1)
    return {k:torch.stack(v.chunk(2),1).cpu().numpy() for k,v in result.items()}
