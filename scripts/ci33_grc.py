"""Screen same-image nonspatial modulation at fixed action and predicate addresses."""
import numpy as np
import torch
from torch.nn import functional as F
from ci29_parent import check
from ci30_predicate import PI


ARMS=['context','global','mean','local','orth','no_orth','patch','misplaced']
PLAN=dict(fit=11646,cal=1312,outer=3124,depths=[3,7,12],primary='context',arms=ARMS,
          mirror=.25,seed=334096,batch=30,reg=.01,clip=1.5,cache=False,test=False,width=128,
          controls='same input and frozen views; exchange modulation only, not the recipient projector',
          screen='both macros and matched TP increase on both parts, outer A+8 and R+2; outer action '
                 'gain vs global/local/orth/patch/misplaced/swap at least 3 with prefix p<.05 each')


def encode(p,rgb):
    from ci33_trial import encode as original
    # The original encoder applies its final normalization exactly once at each requested depth.
    tokens=[]
    def capture(module,args,out):
        check(out.shape[1:]==(3605,384),'Not a full 45x80 grid');tokens.append(out[:,:5].float().clone())
    handle=p.backbone.norm.register_forward_hook(capture)
    try:raw=original(p,rgb)
    finally:handle.remove()
    check(len(tokens)==6,'Expected three levels on each of two views')
    return raw,torch.cat([torch.stack(tokens[:3],1),torch.stack(tokens[3:],1)])


def basis(g):
    # Rank-revealing row-space projection: a missing direction must not be filled by arbitrary QR columns.
    x=g.double();w,v=torch.linalg.eigh(x@x.transpose(-1,-2))
    keep=w>w[...,-1:]*1.e-10
    q=(v.transpose(-1,-2)@x)*torch.where(keep,w.clamp_min(1.e-20).rsqrt(),0.)[...,None]
    error=(q@q.transpose(-1,-2)-torch.diag_embed(keep.double())).abs().amax()
    check(error<1.e-5,'Projection rank');return q,keep.sum(-1)


def remove(x,q):
    return x-(x@q.transpose(-1,-2))@q


def permute_grid(device,gen):
    ids=torch.arange(3600,device=device).reshape(9,16,5,5).transpose(1,2).reshape(45,80)
    reflect=ids.flip(-1).reshape(-1)[ids.flatten().argsort()]
    p=torch.randperm(3600,device=device,generator=gen)
    return p,reflect[p[reflect]]


def paired(v):
    a,f=v.chunk(2);return torch.stack((a,f),1)


def combine(v):
    a,f=v.chunk(2);return .75*a+.25*f[:,PI.tolist()]


def design(raw,g,aux,head,gen):
    v=head.kv.weight.chunk(2)[1];x=raw.flatten(1,2);b=len(x)
    check(g.shape==(b,3,5,384) and b%2==0,'Layer layout')
    a=torch.cat((aux['aa'],aux['ar']),1)
    check((a[:,:4].gt(0).sum(2)==96).all() and (a[:,4:].gt(0).sum(2)==48).all(),'Read budget')
    q,rank=basis(g);energy=[];center=[]
    # Measure projection energy on the actual grid, before and after removing the image mean.
    for i,t in enumerate(x.chunk(3,-1)):
        s=t@q[:,i].float().transpose(1,2);mu=t.mean(1,keepdim=True)
        tot=t.square().sum((1,2));para=s.square().sum((1,2))
        energy.append(para/tot)
        center.append((s-s.mean(1,keepdim=True)).square().sum((1,2))/(t-mu).square().sum((1,2)).clamp_min(1.e-8))
    cos=F.cosine_similarity(*g.chunk(2),dim=-1)
    geo=torch.stack([paired(torch.stack(m,-1)).mean(1) for m in (energy,center)]+[
        cos[:,:,0],cos[:,:,1:].mean(2),paired(rank.float()).mean(1)],-1)
    check(torch.isfinite(geo).all() and geo[:,:,:2].max()<1.001,'Energy')
    order=permute_grid(x.device,gen)
    wrong=torch.cat([u[:,:,p] for u,p in zip(a.chunk(2),order)])
    # Linear projection commutes with a fixed weighted sum. No re-run or token-level cache.
    mean=x.mean(1,keepdim=True);c=torch.cat((a,wrong),1)
    pool=((c@x)-c.sum(2,keepdim=True)*mean).double()
    split=pool.reshape(b,50,3,384).transpose(1,2);res=remove(split,q)
    val=v.double().T
    def scale(t):return F.layer_norm(t.double()@val,(128,))
    def context(t):return scale(t.reshape(b,1,1152))
    scene=context((g[:,:,0]+g[:,:,1:].mean(2))*.5);patch=scale(mean)
    own=scale(pool[:,:25]);orth,sham=scale(res.transpose(1,2).reshape(b,50,1152)).chunk(2,1)
    x=dict(context=orth*scene,global_state=scene.expand_as(own),mean=patch.expand_as(own),
           local=own,orth=orth,no_orth=own*scene,patch=own*patch,misplaced=sham*scene)
    x['global']=x.pop('global_state')
    return {k:combine(x[k]) for k in ARMS},paired(orth),paired(scene.squeeze(1)),geo


class Fisher:
    def __init__(self):self.stats={};self.n=0

    def add(self,x,z,y):
        self.n+=len(z);p=z.sigmoid();w=p*(1.-p);e=y-p
        for k,t in x.items():
            a=F.pad(t.transpose(0,1),(1,0),value=1.)
            self.stats[k]=self.stats.get(k,0)+a.transpose(1,2)@torch.cat((a*w.T[:,:,None],e.T[:,:,None]),2)

    def solve(self):
        ans={}
        for k,s in self.stats.items():
            v=s+s[PI.tolist()];mu=v[:,0,1:-1]/v[:,0,:1]
            h=v[:,1:,1:]-mu[:,:,None]*v[:,:1,1:];a=h[:,:,:-1]
            ridge=PLAN['reg']*a.diagonal(dim1=1,dim2=2).sum(1)
            check((ridge>0).all(),'Constant arm: '+k)
            w=torch.linalg.solve(a+torch.diag_embed(ridge[:,None].expand_as(mu)),h[:,:,-1:]).squeeze(-1)
            check(torch.isfinite(w).all() and torch.allclose(w,w[PI.tolist()],rtol=0,atol=1.e-9),'Nonfinite or not tied')
            w=(w+w[PI.tolist()])*.5
            ans[k]=(w,-(w*mu).sum(1))
        self.stats.clear();return ans


def donor(coarse,g,scene,seed):
    # A nuisance control for the modulation state only. Both views of an image move together.
    rng=np.random.default_rng(seed);ids=np.zeros((len(g),4),int);info=[]
    for j in range(4):
        blocks=np.array_split(coarse[:,j].argsort(kind='stable'),8)
        residual=scene.copy()
        for b in blocks:residual[b]-=residual[b].mean(0)
        denom=np.square(residual).sum();check(denom>0,'No scene variation')
        for trial in range(256):
            for b in blocks:
                key,inv,n=np.unique(g[b],return_inverse=True,return_counts=True);d=int(n.max())
                check(2*d<=len(b),'Dominant source')
                order=b[np.argsort(rng.permutation(len(key))[inv.reshape(-1)],kind='stable')]
                ids[order,j]=np.roll(order,rng.integers(d,len(b)-d+1))
            cosine=float((residual*residual[ids[:,j]]).sum()/denom)
            if abs(cosine)<=.03:break
        check(abs(cosine)<=.03 and (g!=g[ids[:,j]]).all() and all(set(ids[b,j])==set(b) for b in blocks),'Neutrality')
        info.append([cosine,trial+1])
    return ids,info
