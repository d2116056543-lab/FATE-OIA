"""Frozen block-7 predicates and their centered low-rank multiplicative write path."""
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from ci33_bridge import permute,digest_state
from ci33_mid_signal import select
from ci33_full_verify import check,read,audit


class Evidence(nn.Module):
    def __init__(self,weight,bias,mu,std,alpha,spatial):
        super().__init__()
        check((std>0).all() and (alpha>0).all() and (alpha<=1).all(),'Invalid calibration')
        for k,v in locals().copy().items():
            if isinstance(v,torch.Tensor):self.register_buffer(k,v.detach().clone())

    def forward(self,x):
        raw=F.linear(x.float(),self.weight,self.bias)
        norm=((raw-self.mu)/self.std.clamp_min(1.e-4)).clamp(-4,4)
        avg=norm.mean(1,keepdim=True)
        return torch.where(self.spatial,norm-avg,avg)*self.alpha


def evidence(mid,sham=False):
    gate=read(mid/'gate.json');end=read(mid/'COMPLETE.json');meta=read(mid/'manifest.json')
    check(gate['identity']==meta['identity']==end['identity'] and not gate['test_used'] and
          gate['source']==audit.sha(mid/'cal.npz')==end['files']['cal.npz'] and
          audit.sha(mid/'fit.pth')==end['files']['fit.pth'],'Unverified mid probe')
    ck=torch.load(mid/'fit.pth',map_location='cpu',weights_only=True);head=ck['head']
    check(ck['identity']==end['identity'] and digest_state(head)==end['trained'],'Wrong probe')
    k,arms=select(gate);check(len(k)>0,'No eligible channels')
    if sham:arms=np.ones_like(k)
    ix=arms*21+k
    with np.load(mid/'cal.npz',allow_pickle=False) as f:
        moments=[torch.tensor(f[name][arms,k],dtype=torch.float32) for name in ('mean','std')]
    alpha=torch.tensor([gate['rows'][j]['reliability'] for j in k],dtype=torch.float32)
    spatial=torch.tensor([j in gate['spatial'] for j in k])
    check(not spatial.any() or gate['spatial_screen'],'Do not reopen spatial channels')
    return Evidence(head['linear.weight'][ix],head['linear.bias'][ix],*moments,alpha,spatial).eval()


def basis(cov,rank):
    val,u=torch.linalg.eigh((cov.double()+cov.double().T)/2)
    check(torch.isfinite(val).all() and val[-rank]>0,'Insufficient rank')
    return u[:,-rank:].flip(1).contiguous(),float(val[-rank:].sum()/val.sum())


def overlap(u,v):return float(((u.T@v)**2).sum()/u.shape[1])


def random_basis(width,rank):
    generator=torch.Generator().manual_seed(130116)
    r=torch.randn(width,rank,dtype=torch.float64,generator=generator)
    return torch.linalg.qr(r,mode='reduced')[0]


def centered(t):return t-t.mean(1,keepdim=True)


def delta(mid,e,u,w,add=False):
    # Center AFTER the product: zero-mean gates alone need not yield zero-mean writes.
    gate=torch.tanh(e@w)
    a=gate if add else centered((mid.float()@u)*gate)
    return .15*a


def write(h,mid,e,u,w,add=False,cap=.05):
    d=delta(mid,e,u,w,add);patch=h[:,5:]
    # U is orthonormal, so norms can be matched in the low-dimensional coordinates.
    limit=cap*patch.norm(dim=(1,2),keepdim=True)
    d=d*(limit/d.norm(dim=(1,2),keepdim=True).clamp_min(1.e-10)).clamp(max=1.)
    return torch.cat((h[:,:5],patch+d@u.T),1)


@torch.no_grad()
def moments(mid,dh,e):
    # dL/dW at zero can be recovered for ANY basis after the RGB pass. Keep sums, not feature rows.
    x=mid.float().flatten(0,1);g=centered(dh.float()).flatten(0,1)
    ep=e.float().flatten(0,1);k=e.shape[-1]
    bilinear=torch.empty(k,x.shape[-1],x.shape[-1],device=x.device)
    for j in range(k):bilinear[j]=(x*ep[:,j:j+1]).T@g
    return bilinear,ep.T@dh.float().flatten(0,1)


def recover(bilinear,linear,u,add=False):
    if add:return .15*(linear@u)
    return .15*((bilinear@u)*u).sum(1)


def conditions(mid,probes,ids):
    true,sham=[p(mid) for p in probes]
    out={'true':true,'sham':sham}
    if probes[0].spatial.any():out['shuffled']=permute(true,ids)
    return out


def selftest():
    torch.manual_seed(877);n,p,d,k,r=4,132,33,5,6
    u=random_basis(d,r).float();h=torch.randn(n,p+5,d);x=torch.randn(n,p,d);dh=torch.randn_like(x)
    e=torch.randn(n,p,k);e[:,:,0]=e[:,0:1,0].clone()
    m,l=moments(x,dh,e)
    for add in (False,True):
        w=torch.zeros(k,r,requires_grad=True);a=write(h,x,e,u,w,add=add)
        check(torch.equal(a,h),'Nonzero initialization')
        direct=torch.autograd.grad(a[:,5:],w,dh)[0]
        torch.testing.assert_close(direct,recover(m,l,u,add),rtol=3.e-5,atol=4.e-6)
        check(direct.norm()>0 and direct[0].norm()>0,'No image-only gradient')
    w=torch.randn(k,r)*100;out=write(h,x,e,u,w);shift=out[:,5:]-h[:,5:]
    check(torch.equal(out[:,:5],h[:,:5]),'Special tokens changed')
    check((shift.norm(dim=(1,2))<=.05001*h[:,5:].norm(dim=(1,2))).all(),'Excessive perturbation')
    torch.testing.assert_close(shift.mean(1),torch.zeros(n,d),rtol=0,atol=2.e-7)
    torch.testing.assert_close(out[:1],write(h[:1],x[:1],e[:1],u,w))
    check(abs(overlap(u,u)-1.)<1.e-5,'Basis overlap')
    print('MODULATION_VJP_AND_IDENTITY_OK')


if __name__=='__main__':selftest()
