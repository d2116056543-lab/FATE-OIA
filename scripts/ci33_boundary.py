"""Frozen same-frame address interventions. No labels or extra heads at inference."""
import math
import torch
from torch.nn import functional as F
from ci29_parent import check
import ci33_increment as diag

ARMS=('full','tail','cap','cap_random','owned','sham','near','elastic','reverse')
PLAN=dict(budget=96,predicate=48,quota=3,exchange=24,candidates=96,total=384,
          seed=47261,primary='owned',paired_controls=['near','sham'],min_act=.0005,min_tp=5,
          min_reason=.5045,train=False,uses_test=False,cache=False)


def score_from_head(mod,h,s,feat):
    m=h['detail'];f=h['field'];c=s['c']
    hidden=m.path[0](feat)+m.path[1](c)+m.path[2](feat*m.path[3](c).tanh())
    delta=(F.gelu(diag.norm(hidden))*m.aout).sum(-1)
    # Recompute all states: a one-bit marginal shift is not an identity for a joint edit.
    return mod.addon.marginal(s['energy']+delta@f.states.T,f.states)


def attention(s,aa,step):
    dev=aa.device;sz=aa.shape
    score=s['live']@s['k'].transpose(1,2)/math.sqrt(s['k'].size(-1))
    check(tuple(sz[1:])==(4,3600) and (aa.gt(0).sum(-1)==96).all(),'Geometry')
    top=aa>0;prob=score.softmax(-1);mass=(prob*top).sum(-1)
    tail=score.masked_fill(top,-torch.inf).softmax(-1)
    torch.testing.assert_close(prob,mass[...,None]*aa+(1.-mass[...,None])*tail,rtol=1.e-5,atol=2.e-6)
    coarse=aa.unflatten(2,(144,25)).sum(-1);peak=coarse.max(-1).values
    spread=(coarse.sort(-1,descending=True).values.cumsum(-1)<.8).sum(-1)+1
    weights,ix=aa.topk(96,dim=-1);rest=score.masked_fill(top,-torch.inf)
    def allocate(ids,weight=weights):
        out=torch.zeros_like(aa).scatter(2,ids,weight)
        check((out.gt(0).sum(-1)==96).all(),'Duplicate addresses')
        return out
    # The matched control removes the same addresses, carrying exactly the same sorted weights.
    legal=torch.zeros_like(score,dtype=torch.bool).unflatten(2,(144,25))
    legal.scatter_(-1,score.unflatten(2,(144,25)).topk(3,-1).indices,True);legal=legal.flatten(2)
    drop=~legal.gather(2,ix);rank=(drop.long().cumsum(-1)-1).clamp_min(0)
    new=rest.masked_fill(~legal,-torch.inf).topk(96,-1).indices
    gen=torch.Generator(device=dev).manual_seed(PLAN['seed']+step)
    random=torch.rand(sz,device=dev,generator=gen).masked_fill(top,-torch.inf).topk(96,-1).indices
    out={'full':prob,'tail':tail}
    for name,next_ix in [('cap',new),('cap_random',random)]:
        out[name]=allocate(torch.where(drop,next_ix.gather(2,rank),ix))
    check((out['cap'].gt(0).unflatten(2,(144,25)).sum(-1)<=3).all(),'Cap')
    # Compare identity-specific evidence with the same pool, same weights and a wrong mapping.
    candidates=rest.topk(96,-1).indices
    for mode,arm in [('owned','paired'),('sham','wrong'),('near',None)]:
        if arm is not None:
            own=F.one_hot(diag.old.mapping(arm,dev),4).float().T
            saliency=own@(s['r'].sigmoid().unsqueeze(-1)*s['ar'])
            importance=saliency.gather(-1,candidates)
            # Break zero/equal ties by original query rank, not by positional index.
            loc=torch.argsort(importance,dim=-1,descending=True,stable=True)[:,:,:24]
            fill=candidates.gather(-1,loc)
        else:fill=candidates[:,:,:24]
        out[mode]=allocate(torch.cat((ix[:,:,:72],fill),2))
    topval,topix=score.topk(144,-1);widths=[]
    for name,desc in [('elastic',False),('reverse',True)]:
        rank=mass.argsort(1,descending=desc).argsort(1)
        width=144-32*rank;check((width.sum(-1)==384).all(),'Variable budget')
        keep=torch.arange(144,device=dev)<width.unsqueeze(-1)
        out[name]=torch.zeros_like(score).scatter(2,topix,topval.masked_fill(~keep,-torch.inf).softmax(-1))
        check((out[name].gt(0).sum(-1)==width).all(),'Missing allocated positions')
        widths.append(width)
    def change(one,two):return ((one>0)&(two==0)).sum(2)
    meta=torch.stack([1.-mass,spread,peak,(coarse>0).sum(-1),drop.sum(-1),
                      change(out['owned'],out['near']),change(out['owned'],out['sham']),*widths],-1)
    return out,meta


@torch.no_grad()
def interventions(mod,h,raw,step):
    s=diag.extract(mod,h,raw,False);local,aux,_,_=diag.read(mod,h,s,s['live'])
    check(torch.equal(score_from_head(mod,h,s,aux['h']),local['z'][:,:4]),'Base readout')
    alt,meta=attention(s,aux['aa'],step);outputs={}
    for key,att in alt.items():
        check((att.sum(-1)-1.).abs().max()<3.e-6,'Mass')
        logits=score_from_head(mod,h,s,att@s['v']);outputs[key]=torch.stack(logits.chunk(2),1)
    outputs['views']=torch.stack(local['z'].chunk(2),1);outputs['meta']=torch.stack(meta.chunk(2),1)
    return outputs
