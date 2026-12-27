"""Loss dissection, placebo design, and end-to-end small-token CPU checks."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import ci28_trunk as backbone
import ci28_demand as addon
import ci28_exchange as exchange
import ci28_fcrd as source
import ci33_psf as study
from ci33_moments import population
from ci30_audit import sha,save


def dissection(y):
    p=SimpleNamespace(mod=SimpleNamespace(addon=addon,exchange=exchange))
    f=addon.Field(exchange.Field(torch.tensor(y.mean(0)).float(),torch.ones(16)/16,source.polarities()))
    h=nn.ModuleDict({'field':f,'detail':study.old.Witness()})
    indices=[0,1,np.flatnonzero(y[:,16])[0],np.flatnonzero(y[:,21])[0]]
    y=y[indices];g=torch.arange(4).repeat(2);target=torch.tensor(np.vstack((y,y[:,study.dual.FLIP]))).float()
    x=torch.randn(8,144,25,1152,requires_grad=True)
    old=study.old.objective(p,h,x,target,g,'paired',True,False)[0]
    total,r,_,pair,rebuilt=study.losses(p,h,x,target,g)
    assert torch.equal(total,old) and r.shape==(21,)
    torch.testing.assert_close(rebuilt,pair)
    variables=(x,h['detail'].kv.weight,f.factor)
    before=torch.autograd.grad(old,variables);after=torch.autograd.grad(total,variables,retain_graph=True)
    for a,b in zip(before,after):torch.testing.assert_close(a,b,rtol=0,atol=0)
    field,local,aux,z,_=study.old.predict(p.mod,h,x,'paired')
    action=x.new_zeros(())
    labels=(target[:,:4].long()*(1<<torch.arange(4))).sum(1)
    for pred,ref in ((field,None),(local,field['z'][:,:4].detach())):
        a=pred['z'][:,:4];t=target[:,:4]
        # Duplicate four actions to use the independently implemented balanced ranker.
        both=lambda q:torch.cat([q,q],1)
        rank=exchange.ranking(both(a),both(t),None if ref is None else both(ref))
        action=action+F.cross_entropy(pred['energy'],labels)+.1*rank
    action=action+F.binary_cross_entropy_with_logits(z[:,:4],target[:,:4])+.05*study.dual.ranking(both(z[:,:4]),both(t),g)
    terms,_=study.old.pair_terms(target,g,field,local,z,aux,'paired')
    action=action+.25*terms[0]+.15*terms[1]+.05*terms[3]
    torch.testing.assert_close(total-r.sum(),action,atol=2.e-6,rtol=1.e-6)
    for a,b in zip(torch.autograd.grad(total-r.sum(),variables,allow_unused=True),
                   torch.autograd.grad(action,variables,allow_unused=True)):
        if b is None:assert a is None or a.abs().max()<1.e-7
        else:torch.testing.assert_close(a,b,atol=1.e-6,rtol=1.e-5)
    samples=study.measure(p,h,x,target,g);assert torch.isfinite(samples).all()
    return dict(total=float(total.detach()),reason=float(r.detach().sum()),action=float(action.detach()))


def exercise():
    mean=torch.randn(2,3,5,384,1536);second=mean.square()+.1
    bases,report=study.basis(mean,second);del mean,second
    adapter=study.Projection(bases[0]);assert adapter.B.numel()==11520
    gs,gr,ga=torch.randn(3,5,384,6);g=study.route(gs,gr,ga)
    for b,d in [(gs[:,:,:2],g[:,:,:2]-gs[:,:,:2]),(gr[:,:,2:4],g[:,:,2:4]-gr[:,:,2:4])]:
        assert ((b*d).sum((1,2))>=-1.e-4).all() and (d.norm(dim=(1,2))<=.50001*b.norm(dim=(1,2))).all()
    assert (((gs+gr)[:,:,4:]*g[:,:,4:]).sum((1,2))>=-1.e-4).all()
    assert torch.equal(study.route(gs*0,gr*0,ga)[:,:,4:],ga[:,:,4:])
    assert not study.project(-gs,gs,.5).any()
    b=ga.requires_grad_();gram=b.transpose(1,2)@b
    loss=.001*(gram-gram.diagonal(dim1=-2,dim2=-1).mean(1).detach()[:,None,None]*torch.eye(6)).square().sum()
    torch.testing.assert_close(study.spectrum(b),torch.autograd.grad(loss,b)[0],atol=3.e-6,rtol=1.e-5)
    trunk=nn.Module();trunk.blocks=nn.ModuleList(backbone.Block() for _ in range(12));trunk.norm=nn.LayerNorm(384)
    trunk.prepare=lambda x:x;trunk.eval().requires_grad_(False)
    p=SimpleNamespace(backbone=trunk,mod=SimpleNamespace(source=SimpleNamespace(reducer=lambda x:x)))
    x=torch.randn(2,13,384);ctx=study.prefix(p,x);base=study.trunk(p,ctx)
    assert torch.equal(base,study.trunk(p,ctx,adapter.delta()))
    with torch.no_grad():adapter.B.normal_(std=.1);adapter.bound()
    assert adapter.B.norm(dim=1).max()<=1.000001
    a=study.trunk(p,ctx,adapter.delta());b=study.trunk(p,ctx,adapter.delta(),recompute=False)
    c=study.trunk(p,ctx,merged=study.merge(p,adapter));assert torch.equal(a,b) and torch.equal(a,c)
    assert torch.equal(a[:,0],base[:,0]) and not torch.equal(a[:,1:],base[:,1:])
    d=torch.randn_like(a);grad=lambda v:torch.autograd.grad(v,adapter.B,d)[0]
    u=grad(a);torch.testing.assert_close(u,grad(b));assert (u.norm(dim=(1,2))>0).all()
    for role in range(3):assert not torch.equal(c,study.trunk(p,ctx,adapter.delta(role)))
    assert torch.equal(base,study.trunk(p,ctx)) and all(v.grad is None for v in trunk.parameters())
    report.update(norms=u.norm(dim=(1,2)).tolist(),merged_max_error=float((c-a.detach()).abs().max()))
    return report


def run(data):
    torch.set_num_threads(2);torch.manual_seed(132);y=population(data,'outer');assert len(y)==11646
    ix=study.SHAM;flip=study.dual.FLIP;owner=study.old.OWNER
    assert sorted(flip[i] for i in ix)==list(ix) and sorted(owner[i-4] for i in ix)==sorted(owner[15:])
    rates=y.mean(0);pair=lambda i:float(rates[i]+rates[i+3])
    gap,i,j=min((abs(pair(i)-pair(j)),i,j) for i in range(13,16) for j in range(19,22))
    assert sorted((set(range(19,25))-{j,j+3})|{i,i+3})==list(ix)
    r=dict(plan=study.PLAN,exchange=[i,j],residual_frequency_gap=gap,loss=dissection(y),update=exercise(),
           source=sha(Path(study.__file__)),checker=sha(Path(__file__)))
    save(data/'ci33_psf_preflight.json',r);print('PASS',r,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);run(ap.parse_args().data)
