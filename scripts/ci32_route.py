"""An address prior for reading RGB tokens. Predicted masks never enter the value path."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ci29_parent import check
import ci30_predicate as layer

EPOCHS, LR = 2, .00065
TRAIN = ('real','plain','displaced')
TARGETS = [[2,19,20,21],[3,22,23,24]]
PROBES = ('key.weight','query.weight','body.1.weight','readout')


def flat_grid(x):
    return x.reshape(len(x),2,5,9,5,16,5).transpose(4,5).reshape(len(x),2,5,3600)


def priors(q,adaptive=True):
    b=len(q)
    x=torch.arange(80,device=q.device).float()-39.5
    y=torch.arange(45,device=q.device).float()
    half0=3.+(y-21.).clamp_min(0.)*1.02
    half0=half0[None,:,None]
    direct=q[...,0]
    weight=direct*torch.exp(-.5*(x/(1.35*half0))**2)
    mass=weight.sum(-1,keepdim=True)
    mu=(x*weight).sum(-1,keepdim=True)/mass.clamp_min(1.e-6)
    sigma=(((x-mu)**2*weight).sum(-1,keepdim=True)/mass.clamp_min(1.e-6)).sqrt()
    trust=(mass/half0).clamp(0.,1.) if adaptive else torch.zeros_like(mass)
    center=trust*mu.clamp(-10.,10.)
    half=half0+trust*((1.73*sigma).clamp(.55*half0,1.55*half0)-half0)
    d=(x-center)[:,None]*q.new_tensor([-1.,1.])[None,:,None,None]/half[:,None]
    def band(a,s,row,width):
        return -.5*(((d-a)/s)**2+((y[:,None]-row)/width)**2)
    span=torch.stack([band(1.75,.8,32.,7.),band(1.,.45,33.,7.),band(1.6,.9,28.,5.),
                      band(1.15,1.,24.,4.),band(1.5,.8,37.,6.)],2)
    control=flat_grid(span.clamp_min(-24.))
    d0,d1,car,solid,dash,curb,walk,ped=q.unbind(-1)
    targets=torch.stack([d1,solid+dash,car+ped,walk+.3*d0,curb+.25*solid],1)
    # The same mask steers both sides, but in different, image-relative coordinate systems.
    score=span+.87*torch.log(.012+targets[:,None])
    return flat_grid(score.clamp_min(-28.)),control


@torch.no_grad()
def guide(raw,spatial,eval_mode=False):
    q=spatial['real'](raw).sigmoid()
    true,_=priors(q)
    fixed,plain=priors(q,False)
    displaced,_=priors(spatial['displaced'](raw).sigmoid())
    out=dict(real=true,plain=plain,displaced=displaced)
    if eval_mode: out.update(swap=true.flip(1),fixed=fixed)
    return out


class Route(nn.Module):
    def __init__(self):
        super().__init__()
        self.key=nn.Linear(1152,24,bias=False)
        self.query=nn.Linear(8,5*24)
        self.body=nn.Sequential(nn.LayerNorm(1152),nn.Linear(1152,64,bias=False),nn.GELU(),nn.LayerNorm(64))
        self.surround=nn.Sequential(nn.LayerNorm(1152),nn.Linear(1152,64,bias=False),nn.GELU(),nn.LayerNorm(64))
        self.mix=nn.Linear(8,4*5)
        self.readout=nn.Parameter(torch.randn(4,5,64)*.024)

    def forward(self,raw,z,prior,context=True):
        t=z[:,TARGETS].detach().tanh()
        u=torch.cat([t,t.flip(1)],-1)
        v=raw.flatten(1,2).detach()
        k=self.key(v)
        q=self.query(u).reshape(len(v),10,24)
        affin=F.layer_norm((q@k.transpose(1,2))/24**.5,(3600,))
        score=prior.flatten(1,2)+.65*affin
        vals,ids=score.topk(48,-1)
        att=torch.zeros_like(score).scatter(-1,ids,vals.softmax(-1))
        # A neighbourhood at matching height retains local context, unlike a global mean.
        w=att.reshape(len(v),10,9,16,5,5).transpose(3,4).reshape(len(v),10,45,80)
        ring=F.avg_pool2d(w,(5,11),1,(2,5),count_include_pad=True)
        ring=ring/ring.sum((2,3),keepdim=True).clamp_min(1.e-7)
        ring=ring.reshape(len(v),10,9,5,16,5).transpose(3,4).reshape(len(v),10,3600)
        core=att@v
        clean=core-v.mean(1,keepdim=True)
        f=self.body(clean)
        if context: f=f+self.surround(core-ring@v)
        f=f.reshape(len(v),2,5,64)
        mix=self.mix(u).reshape(len(v),2,4,5).softmax(-1)
        value=(f[:,:,None]*self.readout[None,None]).sum(-1)
        return .85*torch.tanh((mix*value).sum(-1)),ids


def objective(h,raw,z,y,guides,key):
    delta,_=h(raw,z,guides[key])
    base=z[:,TARGETS].detach(); label=y[:,TARGETS]
    logits=base+delta
    bce=F.binary_cross_entropy_with_logits(logits,label,reduction='none')
    loss=.5*bce[:,:,0].mean()+.5*bce[:,:,1:].mean()
    d=(label[:,0]-label[:,1]); valid=d.abs()
    relative=F.softplus(-(logits[:,0]-logits[:,1])*d)
    diff=(relative*valid).sum(0)/valid.sum(0).clamp_min(1.)
    return loss+.12*diff.mean()+.035*delta.square().mean()


@torch.no_grad()
def intervene(nets,raw,z,spatial):
    g=guide(raw,spatial,True)
    out={k:nets[k if k in TRAIN else 'real'](raw,z,v)[0] for k,v in g.items()}
    out['no_ring']=nets['real'](raw,z,g['real'],False)[0]
    out['off']=torch.zeros_like(out['real'])
    return out


def decode(native,views,meta):
    base=layer.signed_readout(*native,meta['edges'],meta['prior'])
    out={'baseline':base}
    for name,left in views[0].items():
        right=views[1][name][:,::-1]
        v=base.copy()
        # Maintain the parent's action-logit and explanation-probability view conventions.
        v[:,[2,3]]+=.75*left[:,:,0]+.25*right[:,:,0]
        cols=np.array(TARGETS)[:,1:]
        a=native[0][:,cols].astype(float); b=native[1][:,cols[::-1]].astype(float)
        def mix(x,y):
            return np.logaddexp(np.log(.75)-np.logaddexp(0.,-x),np.log(.25)-np.logaddexp(0.,-y))
        def fused(x,y): return mix(x,y)-mix(-x,-y)
        v[:,cols]+=fused(a+left[:,:,1:],b+right[:,:,1:])-fused(a,b)
        out[name]=v
    out['action_only']=np.c_[out['real'][:,:4],base[:,4:]]
    out['reason_only']=np.c_[base[:,:4],out['real'][:,4:]]
    return out


@torch.no_grad()
def smoke(net):
    device=next(net.parameters()).device
    q=torch.rand(2,45,80,8,device=device)
    a,plain=priors(q); b,_=priors(q.flip(2))
    def image(v): return v.reshape(2,2,5,9,16,5,5).transpose(4,5).reshape(2,2,5,45,80)
    torch.testing.assert_close(image(a),image(b).flip((1,4)),rtol=.0001,atol=.0001)
    check(not torch.equal(a,plain),'No conditioning')
    raw=torch.randn(2,144,25,1152,device=device);z=torch.randn(2,25,device=device)
    d,i=net(raw,z,a);alt,j=net(raw,z,plain)
    check(not torch.equal(i,j) and (d-alt).abs().max()>1.e-5 and d.shape==(2,2,4),'Address insensitive')
    check(torch.isfinite(net(raw,z,priors(torch.zeros_like(q))[0])[0]).all(),'Missing predicate')
    print('verified mirrors, semantic address and fallback',flush=True)
