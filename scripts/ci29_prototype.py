"""A signed concept field upstream of the two SplitRead retrieval operations."""
import copy
import torch
from torch import nn
from torch.nn import functional as F
from ci29_relation import membership,weak_targets


def canonical(track,raw,geo,matrix):
    # W(T^T x) is computed as (W T^T)x. Spatial moments do not depend on patch order.
    w=track.proj.weight.reshape(48,3,384)
    if matrix is not None:
        w=torch.einsum('odh,dih->odi',w,matrix)
    u=F.linear(raw,w.reshape(48,1152)); mu=u.mean(2); diff=u-mu[:,:,None]
    std=(diff.square().mean(2)+1.e-6).sqrt()
    a,b=track.sketch(diff).chunk(2,-1)
    coords=geo.view(9,16,6).flip(1).reshape(144,6)
    code=torch.cat((mu-mu.mean(1,keepdim=True),std,(a*b).mean(2),coords.expand(len(raw),-1,-1)),-1)
    return track.cell(code)


class Field(nn.Module):
    def __init__(self,untied):
        super().__init__()
        # Independent three-way competitions per condition: supports, restricts, background.
        self.front=nn.Parameter(torch.randn(2,3,48))
        self.side=nn.Parameter(torch.randn(3,3,48))
        self.other=nn.Parameter(self.side.detach().clone()) if untied else None
        self.offset=nn.Parameter(torch.zeros(2,3,3))

    def forward(self,native,reflected,geo):
        def dot(x,weights):
            return torch.einsum('bcd,kpd->bckp',F.normalize(x,dim=-1),F.normalize(weights,dim=-1))*6.
        left=dot(native,self.side)+self.offset[0]
        right=dot(reflected,self.side if self.other is None else self.other)+self.offset[1]
        scores=torch.cat((dot(native,self.front),left,right),2)
        # Weak priors allow cross-midline support. No hard crop and no one-hot image partition.
        x=geo[:,0:1]
        centers=geo.new_tensor([0.,0.,-.55,-.55,-.55,.55,.55,.55])
        penalty=.8*(x-centers).square()[None,:,:,None]
        diff=scores[:,:,:,:2]-scores[:,:,:,2:]-penalty
        probs=torch.cat((diff,torch.zeros_like(diff[:,:,:,:1])),3).softmax(-1)
        state=diff.topk(6,dim=1).values.mean(1)
        return probs[:,:,:,:2].flatten(2),state


class Reader(nn.Module):
    def __init__(self,local,mode):
        super().__init__()
        self.local=copy.deepcopy(local)
        self.mode=mode
        self.named=Field(mode=='untied'); self.visual=Field(mode=='untied')
        self.a_gate=nn.Linear(32,4,bias=False); self.a_value=nn.Linear(32,4,bias=False)
        self.r_gate=nn.Linear(16,21,bias=False); self.r_value=nn.Linear(16,21,bias=False)
        self.register_buffer('edge',membership()[1:])

    def aux(self,state,y):
        target,valid,_=weak_targets(y,self.edge)
        diff=state[:,:,0]-state[:,:,1]
        cost=F.binary_cross_entropy_with_logits(diff,target,reduction='none')
        # Average only over observed (template, state) bins to keep the rare signs audible.
        signs=torch.stack([target,1-target],2)*valid[:,:,None]
        counts=signs.sum(0)
        masked=(cost[:,:,None]*signs).sum(0)/counts.clamp_min(1.)
        return masked.sum()/(counts>0).sum().clamp_min(1)

    def maps(self,raw,matrix):
        h=self.local; geo=h.geo
        t=matrix if self.mode!='identity' else None
        def read(track,bank):
            f=track.features(raw,geo)
            reflected=canonical(track,raw,geo,t)
            u,state=bank(f,reflected,geo)
            return f,u-u.mean(1,keepdim=True),state
        a,v,_=read(h.a,self.visual); r,n,s=read(h.r,self.named)
        return a,r,n,v,s

    def predict(self,d,x,parts,control='live'):
        h=self.local; a,r,n,v,_=parts
        if control=='off':
            n=torch.zeros_like(n)
        if control=='wrong':
            # Same values and cells, but interchange the identities of lateral predicates.
            n=torch.cat((n[:,:,:4],n[:,:,10:],n[:,:,4:10]),2)
        if control=='shift':
            n=n.reshape(len(n),9,16,16).roll(8,dims=2).reshape_as(n)
        def read(tr,cell,extra,wg,wv,dense):
            q=tr.query(x['z'].detach().tanh()).reshape(len(cell),-1,48)
            s=F.layer_norm(q@tr.key(cell).transpose(1,2)/48**.5,(144,))
            shift=wg(extra).transpose(1,2)
            score=s+shift
            if dense:
                g=16.*score.softmax(-1)
            else:
                g=torch.zeros_like(score).scatter(2,score.topk(16,-1).indices,1.)*score.sigmoid()
            val=tr.value(cell).transpose(1,2)+wv(extra).transpose(1,2)
            return tr.aggregate(g,val,'dense' if dense else 'fixed'),g
        da,ga=read(h.a,a,torch.cat((n.detach(),v),2),self.a_gate,self.a_value,True)
        dr,gr=read(h.r,r,n,self.r_gate,self.r_value,False)
        energy=x['energy'].detach()+da@h.states.T
        z=torch.cat((d.marginal(energy,h.states),x['z'][:,4:].detach()+dr),1)
        return dict(z=z,energy=energy,ga=ga,gr=gr)


def step_loss(p,reader,raw,x,y,matrix):
    parts=reader.maps(raw,matrix)
    z=reader.predict(p.mod.addon,x,parts)
    aux=reader.aux(parts[-1],y)
    main=p.mod.addon.losses(z,y,reader.local.prior)[0].mean()+.2*p.mod.exchange.ranking(z['z'],y,focus=x['z'])
    return main+(.0 if reader.mode=='anonymous' else .12)*aux,aux,z
