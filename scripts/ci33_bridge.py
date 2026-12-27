"""Frozen predicate maps at block seven. No labels or cross-image statistics at inference."""
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ci33_full_verify import audit, check, read
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fate_oia.engine.ci26_base import digest_state


def load_maps(root,device,sham=False):
    gate=read(root/'gate.json');e=read(root/'COMPLETE.json');m=read(root/'manifest.json')
    check(m['identity']==gate['identity']==e['identity'] and audit.sha(root/'fit.pth')==e['files']['fit.pth'] and
          gate['source']==audit.sha(root/'cal.npz') and not gate['test_used'],'Unverified probe')
    ck=torch.load(root/'fit.pth',map_location='cpu',weights_only=True);p=ck['head']
    check(ck['identity']==e['identity'] and digest_state(p)==e['trained'],'Changed projection')
    rows=gate['rows'];indices=gate['spatial'];n=len(indices);check(n>0,'No supported spatial channels')
    arms=np.array([1 if sham else rows[j]['source'] for j in indices]);ix=arms*21+indices
    with np.load(root/'cal.npz',allow_pickle=False) as f:
        moments=[torch.tensor(f[k][arms,indices],dtype=torch.float32) for k in ('mean','std')]
    return Maps(p['linear.weight'][ix],p['linear.bias'][ix],*moments,
                torch.tensor([rows[j]['reliability'] for j in indices]),torch.tensor(indices),
                torch.tensor([m['positive_weight'][j] for j in indices]),torch.tensor(arms==4)).to(device).eval()


class Maps(nn.Module):
    def __init__(self,weight,bias,mean,std,rel,index,positive_weight,contrast):
        super().__init__()
        for k,v in [('weight',weight),('bias',bias),('mean',mean),('std',std),('rel',rel),
                    ('index',index),('positive_weight',positive_weight),('contrast',contrast)]:
            self.register_buffer(k,v.detach().clone())
        check((std>0).all() and (rel>0).all() and (rel<=1).all(),'Invalid moments or reliability')

    def forward(self,x):
        raw=F.linear(x.float(),self.weight,self.bias)
        high=raw.topk(48,dim=1,sorted=False).values.mean(1)
        logits=torch.where(self.contrast,high-raw.mean(1)+self.bias,high)
        # Positive-weight BCE implies an additive log-weight offset in the population limit.
        # This is a gate score, not a calibrated probability estimate.
        trust=(logits-self.positive_weight.log()).sigmoid()[:,None,:]
        a=((raw-self.mean)/self.std.clamp_min(1.e-4)).clamp(-4.,4.)
        level=a.mean(1,keepdim=True);d=(a-level)*self.rel
        focused=d*trust
        # The static counterfactual preserves per-image total energy, not individual columns.
        static=d*(focused.norm(dim=(1,2),keepdim=True)/d.norm(dim=(1,2),keepdim=True).clamp_min(1.e-8))
        return dict(spatial=focused,static=static,level=level*self.rel*trust,gate=trust)


def permute(d,ids):
    # Same within-image permutation for all predicates; mirror positions follow the reflection.
    n,p,c=d.shape;check(n==2*len(ids) and p==3600,'Expected a paired full grid')
    reflect=torch.arange(p,device=d.device).view(45,80).flip(-1).flatten()
    perm=torch.stack([torch.randperm(p,generator=torch.Generator().manual_seed(321572+int(i))) for i in ids]).to(d.device)
    idx=torch.cat((perm,reflect[perm[:,reflect]]));return d.gather(1,idx[:,:,None].expand(-1,-1,c))


@torch.no_grad()
def prefix(p,im):
    b=p.backbone
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=im.is_cuda):
        h=b.prepare(im)
        for j,block in enumerate(b.blocks[:7],1):
            h=block(h)
            if j==3:low=b.norm(h)[:,5:]
        mid=b.norm(h)[:,5:]
    return low,mid,h


def inject(h,maps,write,cap=.02):
    patch=h[:,5:];delta=maps@write
    bound=cap*patch.norm(dim=(1,2),keepdim=True)
    delta=delta*torch.clamp(bound/delta.norm(dim=(1,2),keepdim=True).clamp_min(1.e-8),max=1.)
    return torch.cat((h[:,:5],patch+delta),1)


def suffix(p,ctx,h):
    b=p.backbone;low,mid,_=ctx
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=h.is_cuda,cache_enabled=False):
        for block in b.blocks[7:]:h=block(h)
        last=b.norm(h)[:,5:]
    return p.mod.source.reducer(torch.stack((low,mid,last),dim=1)).float()


def check_maps():
    torch.manual_seed(4110);torch.set_num_threads(2);n=4;c=6
    x=torch.randn(n,3600,384);h=torch.randn(n,3605,384)
    m=Maps(torch.randn(c,384)*.025,torch.randn(c),torch.zeros(c),torch.ones(c),torch.rand(c),
           torch.arange(c),torch.ones(c)*2,torch.arange(c)%2==0)
    v=m(x);d=v['spatial'];u=permute(d,[1,2])
    torch.testing.assert_close(u.sort(1).values,d.sort(1).values,atol=0,rtol=0)
    torch.testing.assert_close(d.mean(1),torch.zeros(n,c),atol=2.e-7,rtol=0)
    torch.testing.assert_close(d.norm(dim=(1,2)),v['static'].norm(dim=(1,2)))
    torch.testing.assert_close(d[:1],m(x[:1])['spatial'],rtol=1.e-5,atol=1.e-6)
    w=torch.zeros(c,384,requires_grad=True);a=inject(h,d,w)
    check(torch.equal(a,h),'Zero is not identity')
    dh=torch.randn_like(h);(a*dh).sum().backward();expected=d.flatten(0,1).T@dh[:,5:].flatten(0,1)
    torch.testing.assert_close(w.grad,expected,atol=2.e-4,rtol=2.e-4)
    check(torch.isfinite(w.grad).all() and w.grad.norm()>0,'Closed gradient at zero')
    z=inject(h,d,torch.randn_like(w)*100)
    check(torch.equal(z[:,:5],h[:,:5]) and ((z-h).norm(dim=(1,2))<=h[:,5:].norm(dim=(1,2))*.02001).all(),'Cap')
    print('MAP_CONTROLS_PASS',d.shape,float(w.grad.norm()))


if __name__=='__main__':check_maps()
