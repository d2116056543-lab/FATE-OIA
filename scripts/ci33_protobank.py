"""Streaming spherical prototypes: prefix-excluded banks plus one deployment bank."""
import numpy as np
import torch
from torch.nn import functional as F
from ci33_claim_screen import folds
from ci33_witness import OWNER
from ci30_predicate import PI
from ci29_parent import check


PLAN=dict(k=4,seed=334151,min_positive=25,beta=8.,alpha=4.,folds=5,
          arm=['primary','random','naive','outside','pooled','wrong_regime','unconditional'],
          fit='streaming mini-batch spherical means, no retained embeddings',
          gate='covariate residual median >=.40, mean share below .25 and both AP and AUC on each task beat random and outside')
SIDE=(PI[4:]-4).tolist()


def random_groups(g, fold):
    # Exchange complete prefixes of identical size, within fold. Preserve the label histogram.
    rng=np.random.default_rng(PLAN['seed']);order=np.arange(len(g));buckets={}
    _,ids=np.unique(g,return_inverse=True);ids=ids.reshape(-1);q=np.argsort(ids,kind='stable')
    for block in np.split(q,np.flatnonzero(np.diff(ids[q]))+1):
        buckets.setdefault((int(fold[block[0]]),len(block)),[]).append(block)
    for blocks in buckets.values():
        a=np.asarray(blocks)[rng.permutation(len(blocks))];order[a]=np.roll(a,1,axis=0)
    check(np.array_equal(np.sort(order),np.arange(len(order))) and np.array_equal(fold,fold[order]),'Sham or fold leak')
    return order


def membership(y,sham):
    r=y[:,4:];a=y[:,:4][:,OWNER];fake=sham[:,4:];fa=sham[:,:4][:,OWNER]
    neg=torch.arange(21,device=y.device)[None]>=15
    # Label-conditioned references, not certified physical negatives.
    return torch.stack((r,~r&(a==neg),~r,fake,~fake&(fa==neg)),1)


def update(sums,counts,emb,member,limits):
    # [fold,reference,class,cluster,channel], [class,example,channel].
    k=sums.size(3);target=torch.arange(k,device=sums.device)
    labels=member.bool();x=F.normalize(emb,dim=-1)
    sel=labels.long().cumsum(-1)-1+counts.sum(-1,keepdim=True)
    start=(sel[...,None]==target)&labels[...,None]&(target<limits[...,None,None])
    initial=start.transpose(-1,-2).float()@x
    sim=x@F.normalize(sums+initial,dim=-1).transpose(-1,-2)
    sim.masked_fill_((target>=limits[...,None,None])|((counts+start.sum(-2))==0)[...,None,:],-1e4)
    idx=sim.argmax(-1);idx=torch.where(start.any(-1),sel,idx)
    assign=(target==idx[...,None])&labels[...,None]
    sums.add_(assign.transpose(-1,-2).float()@x);counts.add_(assign.sum(-2))


class Bank:
    def __init__(self,y,g,device):
        fold,_=folds(g);self.fold=fold;self.rand=random_groups(g,fold)
        self.y=torch.as_tensor(y,device=device,dtype=torch.bool)
        self.fake=self.y[torch.as_tensor(self.rand,device=device)]
        self.allowed=torch.as_tensor(fold[None]!=np.arange(6)[:,None],device=device)
        label=self.y[:,4:];support=label|label[:,SIDE]
        self.limit=((self.allowed.float()@support.float())//25).long().clamp(1,4)
        self.a_limit=torch.full((6,1,4),4,device=device,dtype=torch.long)
        self.state={}
        for name,n,c in [('r',5,21),('a',1,4)]:
            self.state[name]=torch.zeros(6,n,c,4,128,device=device)
            self.state[name+'n']=torch.zeros(6,n,c,4,device=device,dtype=torch.long)
        self.state['limit']=self.limit

    @torch.no_grad()
    def add(self,ix,s):
        ids=torch.as_tensor(ix,device=self.y.device);allow=self.allowed[:,ids].repeat(1,2)
        def both(y):
            z=y[ids];return torch.cat((z,z[:,PI.tolist()]))
        cond=membership(both(self.y),both(self.fake)).permute(1,2,0)
        for key,v,valid,rev,lim in [('r',s['hr'],cond,SIDE,self.limit[:,None,:]),
                    ('a',s['aux']['h'],torch.ones_like(cond[:1,:4]),[0,1,3,2],self.a_limit)]:
            x=v.transpose(0,1); mask=valid[None]&allow[:,None,None,:]
            paired=(torch.arange(len(rev),device=x.device)!=torch.tensor(rev,device=x.device))
            # Compute each pair once in a canonical order, then copy the identical centers.
            more=mask[:,:,rev]&paired[None,None,:,None]
            update(self.state[key],self.state[key+'n'],torch.cat((x,x[rev]),1),torch.cat((mask,more),-1),lim)
            for j,other in enumerate(rev):
                if other<j:
                    for field in (key,key+'n'):
                        self.state[field][:,:,j].copy_(self.state[field][:,:,other])

    def finish(self):
        for key,rev in [('r',SIDE),('a',[0,1,3,2])]:
            counts=self.state[key+'n'];value=self.state[key]
            lim=self.limit[:,None,:] if key=='r' else self.a_limit
            good=torch.arange(4,device=value.device)<lim[...,None]
            check(torch.isfinite(value).all() and torch.equal(counts>0,good.expand_as(counts)) and
                  torch.equal(value,value[:,:,rev]) and torch.equal(counts,counts[:,:,rev]),'Incomplete or untied bank')
        return {k:v.cpu() for k,v in self.state.items()}
