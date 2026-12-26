"""OIA-only conditional evidence: a split of the parent's survival mass, not two action votes."""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ci29_parent import check
import ci30_predicate as layer

OIA_ONLY=True
TRAIN=('real','plain','shuffled','no_flow')
CONTROLS=('plain','shuffled','no_flow','swap')
PROBES=('key.weight','value.1.weight','quality','edit','reasons')
EPOCHS,LR=2,.00065


def labels(y):
    a=y[:,:4].bool()
    explicit=torch.stack([y[:,i:j].bool().any(1) for i,j in ((5,7),(11,13),(13,16),(16,19))],1)
    other=torch.zeros_like(a)
    other[:,0]=y[:,4].bool(); other[:,1]=y[:,7:11].bool().any(1)
    target=torch.stack((a&explicit,a&(~explicit|other)),2)
    # A named condition does not make an unreported alternative a known negative.
    valid=torch.stack((torch.ones_like(a),~a|~explicit|other),2)
    return target,valid


def permute_positive(y,rnd):
    # Permute the entire annotation pattern within positives of each action, preserving overlaps.
    a=y[:,:4].bool().T
    idx=(rnd+2*(~a).float()).argsort(1)
    order=torch.arange(len(y),device=y.device)[None].expand_as(idx)
    original=(order+len(y)*(~a).long()).argsort(1)
    return torch.where(a,idx.gather(1,original.argsort(1)),order).T


def split_update(z,quality,change):
    # H=-log(1-p). H1+H2=H at zero change even when both causes co-occur.
    base=z.clamp(-16.,16.)
    hazard=F.softplus(base)
    weights=quality.softmax(-1)
    gain=(weights*change.expm1()).sum(-1)
    updated=hazard*(1.+gain)
    return (updated.expm1().log()-hazard.expm1().log()).clamp(-.8,.8)


class Route(nn.Module):
    def __init__(self):
        super().__init__()
        self.key=nn.Linear(1152,6,bias=False)
        self.value=nn.Sequential(nn.LayerNorm(1152),nn.Linear(1152,96,bias=False),nn.GELU(),nn.LayerNorm(96))
        self.quality=nn.Parameter(.025*torch.randn(6,96))
        self.bias=nn.Parameter(torch.tensor([-1.,-1.,-1.,-1.,-3.,-1.]))
        self.edit=nn.Parameter(.005*torch.randn(6,96))
        self.flow=nn.Linear(4*96,96,bias=False)
        self.reasons=nn.Parameter(.005*torch.randn(21,96))
        self.register_buffer('ties',torch.tensor([0,1,2,3,4,5,4,5]))
        self.register_buffer('mapping',torch.tensor([1,0,0,3,3,3,3,2,2,4,4,4,6,6,6,5,5,5,7,7,7]))
        x=torch.linspace(-1.,1.,80); y=torch.linspace(-1.,1.,45)[:,None]
        loc=torch.stack([-.5*((x-a)**2/(s*s)+(y-b)**2/(t*t)) for a,b,s,t in
            [(0.,0.,.75,.65),(0.,.16,.52,.38),(0.,-.25,.68,.42),(0.,.20,.54,.40),
             (-.32,-.05,.54,.52),(-.48,.30,.43,.39),(.32,-.05,.54,.52),(.48,.30,.43,.39)]])
        self.register_buffer('geo',loc.view(8,9,5,16,5).transpose(2,3).reshape(8,3600))

    def forward(self,raw,z,mode='real'):
        v=raw.flatten(1,2).detach()
        score=self.key(v).transpose(1,2)[:,self.ties]+self.geo
        w=score.softmax(-1)
        h=self.value(w@v)
        high=h[:,:4]; side=h[:,4:].reshape(len(h),2,2,96)
        condition=self.flow(high.detach().flatten(1)).tanh()
        if mode=='no_flow': condition=condition*0.
        side=torch.stack((side[:,:,0],side[:,:,1]*(1.+.5*condition[:,None])),2)
        h=torch.cat((high,side.flatten(1,2)),1)
        quality=((h*self.quality[self.ties]).sum(-1)+self.bias[self.ties]).reshape(len(v),4,2)
        amount=.45*torch.tanh((h*self.edit[self.ties]).sum(-1).reshape(len(v),4,2))
        q=quality.flip(-1) if mode=='swap' else quality
        if mode=='uniform': q=torch.zeros_like(q)
        action=split_update(z[:,:4].detach(),q,amount)
        # Reasons share visual witnesses but may not backpropagate through mode scores.
        confidence=quality.detach().sigmoid().flatten(1)[:,self.mapping]
        reason=.55*torch.tanh((h[:,self.mapping]*self.reasons).sum(-1))*(.5+confidence)
        if mode=='front_only': action=action*action.new_tensor([1,1,0,0]); reason=reason.clone(); reason[:,9:]=0
        if mode=='side_only': action=action*action.new_tensor([0,0,1,1]); reason=reason.clone(); reason[:,:9]=0
        return torch.cat((action,reason),1),quality


def guide(raw,spatial):
    return {'rnd':torch.rand(4,len(raw),device=raw.device)}


def prepare_loss(g,z,meta,names):
    a=z[:,:4];r=z[:,4:]; w=z.new_tensor(meta['edges']); prior=z.new_tensor(meta['prior'])[:4]
    dr=(F.logsigmoid(a)-prior.log())@w.relu()+(F.logsigmoid(-a)-torch.log1p(-prior))@(-w).relu()
    g['base']=torch.cat((a+F.softplus(r)@w.T,r+dr),1).detach()


def objective(h,raw,z,y,g,key):
    delta,quality=h(raw,z,key)
    bce=F.binary_cross_entropy_with_logits(g['base']+delta,y.float(),reduction='none')
    loss=.5*(bce[:,:4].mean()+bce[:,4:].mean())+.025*delta.square().mean()
    if key=='plain': return loss
    target,mask=labels(y)
    if key=='shuffled':
        order=permute_positive(y,g['rnd'])[:,:,None].expand_as(target)
        target=target.gather(0,order); mask=mask.gather(0,order)
    aux=F.binary_cross_entropy_with_logits(quality,target.float(),reduction='none')
    scale=.15+.10*math.cos(math.pi*g['progress'])
    return loss+scale*((aux*mask).sum(0)/mask.sum(0).clamp_min(1)).mean()


@torch.no_grad()
def intervene(nets,raw,z,spatial):
    out={k:nets[k](raw,z,k)[0] for k in TRAIN}
    for k in ('swap','uniform','front_only','side_only'):
        out[k]=nets['real'](raw,z,k)[0]
    out['off']=torch.zeros_like(out['real'])
    return out


def decode(native,views,meta):
    base=layer.signed_readout(*native,meta['edges'],meta['prior'])
    out={'baseline':base}
    a,b=(np.asarray(x,dtype=float) for x in native)
    def fuse(x,y):
        def mix(u,v): return np.logaddexp(np.log(.75)-np.logaddexp(0.,-u),np.log(.25)-np.logaddexp(0.,-v))
        return mix(x,y)-mix(-x,-y)
    for name,x in views[0].items():
        y=views[1][name][:,layer.PI]
        r,s=a[:,4:],b[:,layer.PI[4:]]
        dr=fuse(r+x[:,4:],s+y[:,4:])-fuse(r,s)
        out[name]=base+np.c_[.75*x[:,:4]+.25*y[:,:4],dr]
    out['action_only']=np.c_[out['real'][:,:4],base[:,4:]]
    out['reason_only']=np.c_[base[:,:4],out['real'][:,4:]]
    return out


@torch.no_grad()
def smoke(net):
    from fate_oia.engine.ci26_base import console
    device=next(net.parameters()).device
    y=torch.randint(0,2,(60,25),device=device).bool()
    target,mask=labels(y)
    check(torch.equal(target.any(-1),y[:,:4]) and (target<=mask).all(),'Incomplete positive modes')
    idx=permute_positive(y,torch.rand(4,len(y),device=device))
    check(torch.equal(idx.sort(0).values,torch.arange(len(y),device=device)[:,None].expand_as(idx)) and
          torch.equal(y[:,:4].gather(0,idx),y[:,:4]),'Broken matched control')
    raw=torch.randn(2,144,25,1152,device=device); z=torch.randn(2,25,device=device)
    v,q=net(raw,z)
    check(torch.equal(split_update(z[:,:4],q,torch.zeros_like(q)),torch.zeros_like(z[:,:4])),'Nonzero null update')
    torch.testing.assert_close(net(raw[:1],z[:1])[0],v[:1],atol=2.e-5,rtol=1.e-4)
    check((v-net(raw,z,'swap')[0]).abs().max()>1.e-6 and (v-net(raw,z,'no_flow')[0]).abs().max()>1.e-6,'Dead role path')
    console('verified role masks, conditional permutation, null update, batch and context interventions')
