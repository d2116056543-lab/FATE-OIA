"""Direction-conditioned, coarse/fine prototype comparisons. No inference-time labels."""
import torch
from torch import nn
from torch.nn import functional as F
from ci29_relation import membership,weak_targets


def unpack(z):
    return z[:,:25],z[:,25:]


def support(z,dr,bias,signs):
    r=z[:,4:].detach()
    shift=torch.tanh(.5*(r+dr.detach()-bias))-torch.tanh(.5*(r-bias))
    return (shift[:,None,:]*signs).sum(-1)


def resolve(d,states,z,energy,da,dr,bias,signs,bridge):
    shift=support(z,dr,bias,signs)
    new=energy+(da+bridge*shift)@states.T
    return dict(energy=new,z=torch.cat((d.marginal(new,states),z[:,4:]+dr),1))


class ScopeTrack(nn.Module):
    def __init__(self,geo,n,mode):
        super().__init__()
        self.mode=mode
        self.register_buffer('geo',geo.detach().cpu().clone())
        self.query=nn.Linear(25,3*32)
        self.keys=nn.Linear(1152,32,bias=False)
        self.coord=nn.Linear(6,3,bias=False)
        self.low=nn.Linear(768,48,bias=False)
        self.high=nn.Linear(384,48,bias=False)
        self.proto=nn.Parameter(torch.randn(3,8,48))
        self.scales=nn.Parameter(torch.zeros(3,2))
        self.fine=nn.LayerNorm(48)
        self.left=nn.Linear(48,24,bias=False);self.right=nn.Linear(48,24,bias=False)
        self.pair=nn.Sequential(nn.Linear(48*3+24+6,64),nn.GELU(),nn.LayerNorm(64))
        self.out=nn.Linear(64,n,bias=False)
        self.register_buffer('owners',torch.tensor([0,0,1,2] if n==4 else [0]*9+[1]*3+[2]*3+[1]*3+[2]*3))
        self.register_buffer('assign',F.one_hot(self.owners,3).T.float())
        self.register_buffer('centers',torch.tensor([0.,-.52,.52]))

    def locate(self,avg,z,wrong=False):
        centered=avg-avg.mean(1,keepdim=True)
        q=self.query(z.detach().tanh()).view(-1,3,32)
        score=q@self.keys(centered).transpose(1,2)/32**.5+self.coord(self.geo).T
        spatial=-(self.geo[:,0][None]-self.centers[:,None]).square()
        score=F.layer_norm(score,(144,))+.95*spatial[None]
        near=score.topk(4,-1).indices
        line=near//16
        candidates=line[...,None]*16+torch.arange(16,device=z.device)
        other=score.gather(2,candidates.flatten(2)).reshape_as(candidates)
        invalid=(candidates[...,None]==near[:,:,None,None,:]).any(-1)|((candidates-near[...,None]).abs()<3)
        far=line*16+other.masked_fill(invalid,torch.inf).argmin(-1)
        w=score.gather(2,near).softmax(-1)
        if wrong:
            # Keep the exact same multiset of cells: invert the front pair and swap sides.
            near,far=(torch.stack((far[:,0],near[:,2],near[:,1]),1),
                      torch.stack((near[:,0],far[:,2],far[:,1]),1))
            w=w[:,[0,2,1]]
        return near,far,w

    def project(self,raw):
        return self.low(raw[...,:768])+self.high(raw[...,768:])

    def features(self,raw,avg,z,wrong=False):
        near,far,w=self.locate(avg,z,wrong)
        index=torch.cat((near,far),2)
        if self.mode=='pool':
            # Equal-size global control: all 144 cells become eight 18-cell means.
            parts=avg.reshape(len(avg),8,18,1152).mean(2)
            global_avg=parts.mean(1,keepdim=True)
            control=(parts-global_avg).square().mean(1,keepdim=True).sqrt()
            coarse=torch.cat((global_avg,control),1)
            mu=self.project(coarse)[:,None,:,None,:].expand(-1,3,-1,4,-1).reshape(len(raw),3,8,48)
            # Keep query/key capacity in the control, using four nonlocal half-image mixtures.
            broad=avg.reshape(len(avg),36,4,1152).mean(1)
            mu=mu+self.project(broad-global_avg).repeat(1,2,1)[:,None]
            broad_score=self.query(z.tanh()).reshape(len(z),3,32)@self.keys(broad-global_avg).transpose(1,2)
            w=(broad_score/32**.5+self.coord(self.geo.reshape(36,4,6).mean(0)).T).softmax(-1)
            # Shared prototypes mix global spatial moments, never query local content.
            residual=self.project(parts-global_avg)[:,None,None].expand(-1,3,8,-1,-1)
            loc=self.geo.new_zeros(len(raw),3,4,6)
        else:
            patch=raw[torch.arange(len(raw),device=raw.device)[:,None,None],index]
            proj=self.project(patch)
            local=proj.mean(3)
            mu=local-self.project(avg.mean(1))[:,None,None]
            residual=proj-local[:,:,:,None]
            loc=self.geo[near]-self.geo[far]
        weight=(residual@self.proto[None,:,None].transpose(-1,-2)/48**.5).softmax(-2)
        fine=self.fine((weight.mean(-1)[...,None]*residual).sum(3))
        mix=self.scales.softmax(-1)
        cells=mix[None,:,0,None,None]*F.layer_norm(mu,(48,))+mix[None,:,1,None,None]*fine
        target,reference=cells.chunk(2,2)
        code=torch.cat((target,reference,target-reference,self.left(target)*self.right(reference),loc),-1)
        feat=self.pair((w[...,None]*code).sum(2))
        return feat,index

    def contrast(self,feat):
        if self.mode!='contrast':
            return feat
        # Keep common context with half gain, rather than treating both sides as independent.
        background=.5*(feat.sum(1,keepdim=True)-feat)
        return feat-.5*background.detach()

    def output(self,feat):
        return (self.out(feat)*self.assign).sum(1)


class Adapter(nn.Module):
    def __init__(self,geo,mode='contrast'):
        super().__init__()
        self.action=ScopeTrack(geo,4,mode);self.reason=ScopeTrack(geo,21,mode)
        self.state=nn.Linear(64,3);self.report=nn.Linear(64,3)
        self.register_buffer('edge',membership())
        self.bridge=nn.Parameter(torch.zeros(4))
        self.scale=nn.Parameter(torch.full((4,),-1.4))

    def decode(self,ac,rc,anonymous=False):
        state=self.state(rc).flatten(1); report=self.report(rc).flatten(1)
        sign=(state.tanh()@self.edge)*.3
        reliable=.35+.65*(report.sigmoid()@self.edge.abs())
        dr=self.reason.output(rc)
        if not anonymous:
            dr=(dr+sign)*reliable
        dr=1.1*dr.tanh()
        da=(.12+1.15*self.scale.sigmoid())*self.action.output(ac).tanh()
        return dict(da=da,dr=dr,state=state,report=report)

    def forward(self,raw,avg,z,wrong=False,anonymous=False):
        a,ai=self.action.features(raw,avg,z,wrong)
        r,ri=self.reason.features(raw,avg,z,wrong)
        pred=self.decode(self.action.contrast(a),self.reason.contrast(r),anonymous)
        return dict(**pred,a=a,r=r,ai=ai,ri=ri)

    def intervention(self,pred,target,valid,groups,anonymous):
        # Swap encoded eight-cell bundles, not RGB. Unmarked labels are never opposites.
        a,r=pred['a'],pred['r']
        n=len(r)
        different=groups[:,None]!=groups[None,:]
        partner=different.float().argmax(1)
        off=torch.tensor([1,2,1],device=r.device)
        def swap_other(v,track):
            change=v[partner][:,off]-v[:,off]
            return track.contrast(v)-.25*change.detach()
        other=self.decode(swap_other(a,self.action),swap_other(r,self.reason),anonymous)
        inv=sum((other[k]-pred[k]).square().mean(1) for k in ['da','dr'])
        inv=(inv*different.any(1)).mean()
        if anonymous:
            return .25*inv
        explicit=(target[:,None]!=target[None,:]) & valid[:,None].bool() & valid[None,:].bool()
        explicit=explicit & different[:,:,None]
        donor=explicit.float().argmax(1)
        scope=torch.arange(9,device=r.device)//3
        own=r[:,scope]; foreign=r[donor,scope]
        changed=self.reason.contrast(r)[:,scope]-own+foreign
        delta=(self.state(changed)-self.state(self.reason.contrast(r)[:,scope]))
        delta=delta.gather(2,(torch.arange(9,device=r.device)%3)[None,:,None].expand(n,-1,-1)).squeeze(2)
        ok=explicit.any(1)
        sens=(F.relu(.2+delta*(2*target-1))*ok).sum()/ok.sum().clamp_min(1)
        return .25*inv+.1*sens

    def loss(self,p,raw,avg,base,y,bias,signs,anonymous=False,groups=None):
        z,energy=unpack(base)
        pred=self(raw,avg,z,anonymous=anonymous)
        d=p.mod.addon; states=p.net['field'].states
        out=resolve(d,states,z,energy,pred['da'],pred['dr'],bias,signs,self.bridge.sigmoid())
        k=(y[:,:4].long()*(1<<torch.arange(4,device=y.device))).sum(1)
        action=F.cross_entropy(out['energy'],k)
        weights=(-bias*.5).exp().clamp(1.,5.)
        reason=F.binary_cross_entropy_with_logits(out['z'][:,4:]+weights.log(),y[:,4:],pos_weight=weights)
        target,valid,reported=weak_targets(y,self.edge)
        state_loss=F.binary_cross_entropy_with_logits(pred['state'],target,reduction='none')
        aux=(state_loss*valid).sum()/valid.sum().clamp_min(1.)
        aux=aux+F.binary_cross_entropy_with_logits(pred['report'],reported)
        penalty=.025*pred['da'].square().mean()+.02*pred['dr'].square().mean()
        loss=action+4*reason+.2*p.mod.exchange.ranking(out['z'],y,focus=z)+penalty
        if groups is not None and self.reason.mode=='contrast':
            loss=loss+self.intervention(pred,target,valid,groups,anonymous)
        return loss+(0. if anonymous else .08)*aux,action
