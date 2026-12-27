"""Within-address log-moment probes. No additional visual positions in the primary arm."""
import numpy as np
import torch
from torch.nn import functional as F
from ci29_parent import check
from ci30_predicate import PI, sigmoid


PLAN=dict(fit=11646,cal=0,outer=3124,batch=30,seed=334092,reg=.01,clip=1.5,
          primary='bipolar',arms=['bipolar','mean','variance','upper','outside','margin'],
          cache=False,test=False,mirror=.25,temperature=1.,budgets=[96,48],
          gate='A+8 R+2 matched, both macros improve, A+5 over mean/variance/outside/neutral p<.05; '
               'mixed FN -3, no silent harm, front silent FP -3, rare AP nondecreasing, rate within .0015')


def patch_stats(x,weight):
    t=x.double();a=weight.double();a=a/a.sum(-1,keepdim=True)
    mu=(a*t).sum(-1,keepdim=True);d=t-mu
    plus=torch.logsumexp(a.log()+d,-1);minus=torch.logsumexp(a.log()-d,-1)
    return torch.stack((mu.squeeze(-1),plus,minus,(a*d.square()).sum(-1)),-1)


def gather(v,a,n,gen):
    w,ids=a.topk(n,dim=-1)
    check((a.gt(0).sum(-1)==n).all() and (w>0).all(),'Address budget')
    outside=torch.rand(a.shape,device=a.device,generator=gen).masked_fill(a>0,-1.).topk(n,dim=2).indices
    check(not a.gather(2,outside).any(),'Overlap')
    b=torch.arange(len(v),device=v.device)[:,None,None]
    return w,v[b,ids],v[b,outside]


def action(m,x,c):
    u=m.path[0](x)+m.path[1](c)[:,:,None]+m.path[2](x*m.path[3](c).tanh()[:,:,None])
    return (F.gelu(F.layer_norm(u,(128,)))*m.aout[:,None]).sum(-1)


def moments(m,v,aux,gen):
    wa,va,other=gather(v-v.mean(1,keepdim=True),aux['aa'],96,gen)
    wr,vr,off=gather(v,aux['ar'],48,gen)
    # Reconstruct before reducing: a change of evidence cannot be a change of address.
    for patch,w,key in [(va,wa,'h'),(vr,wr,'hr')]:
        torch.testing.assert_close((patch.double()*w.double()[...,None]).sum(2),aux[key].double(),rtol=.002,atol=.003)
    result=[]
    for pa,pr in [(va,vr),(other,off)]:
        u=action(m,pa,aux['c']);s=(pr*m.rout[:,None]).sum(-1)
        t=torch.cat((patch_stats(u,wa),patch_stats(s,wr)),1)
        check(torch.isfinite(t).all() and t[:,:,1:].min()>-1.e-9,'Jensen or finite')
        native,flip=t.chunk(2);result.append((.75*native+.25*flip[:,PI.tolist()]).cpu().numpy())
    return result


def features(inside,outside,offset):
    pos,neg=inside[:,:,1],inside[:,:,2];mean=inside[:,:,0];var=inside[:,:,3]
    def four(x):
        a,b,c=x[:,:,0],x[:,:,1],x[:,:,2]
        return np.stack([a+b,b,c-a,c],2)
    def join(*values):return np.stack(values,2)
    # For linear reason heads the weighted mean is already in the original logit.
    # Use gap-only terms for the primary reason probe, not another copy of that logit.
    full=four(inside);full[:,4:,0::2]=0.
    wrong=four(outside);wrong[:,4:,0::2]=0.
    return dict(bipolar=full,mean=join(mean),variance=join(mean,var),
                upper=join(mean+pos,pos),outside=wrong,margin=join(offset))


class Fit:
    def __init__(self):self.n=0;self.stats={}

    def add(self,x,offset,y):
        p=sigmoid(offset);weight=p*(1.-p);res=y-p;self.n+=len(p)
        for k,t in x.items():
            a=np.concatenate((np.ones((*t.shape[:2],1)),t),2).transpose(1,0,2)
            b=np.concatenate((a*weight.T[:,:,None],res.T[:,:,None]),2)
            self.stats[k]=self.stats.get(k,0)+a.transpose(0,2,1)@b

    def solve(self):
        params={}
        for k,u in self.stats.items():
            s=u+u[PI];mean=s[:,0,1:-1]/s[:,0,:1]
            h=s[:,1:,1:]-mean[:,:,None]*s[:,:1,1:]
            a=h[:,:,:-1];b=h[:,:,-1:];lam=PLAN['reg']*np.trace(a,axis1=1,axis2=2)
            check((lam>0).all(),'Degenerate feature '+k)
            w=np.linalg.solve(a+lam[:,None,None]*np.eye(a.shape[1]),b).squeeze(-1)
            check(np.isfinite(w).all() and np.array_equal(w,w[PI]),'Nonfinite or untied')
            params[k]=dict(mean=mean.tolist(),coef=w.tolist())
        return params


def apply(x,params):
    return np.stack([((x[k]-params[k]['mean'])*params[k]['coef']).sum(-1) for k in PLAN['arms']],1)
