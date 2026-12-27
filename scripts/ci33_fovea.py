"""Predicate-guided paired native/low-frequency crops, using only the existing ViT."""
import numpy as np
import torch
from torch.nn import functional as F
from ci29_parent import check
from ci30_predicate import PI
from ci33_witness import OWNER


ARMS=['innovation','action','shift','fixed','native','shadow','no_interaction']
PLAN=dict(primary='innovation',arms=ARMS,seed=334098,mirror=.25,fit=11646,cal=1312,outer=3124,
          batch=30,tiles=8,per_action=2,coarse=[9,16],native=80,shadow=40,render=70,clip=1.5,
          reg=.01,cache=False,test=False,depths=[3,7,12],frozen=True,
          screen='vs mass: both parts improve action macro and quota TP, no reason loss; outer >=8 action TP '
                 'p<.05 vs base, >=3 and p<.05 vs action, shift, fixed, shadow. No test transfer on failure.')


class DualResolution:
    def __call__(self,image):
        from PIL import Image
        check(image.size==(1280,720) and image.mode=='RGB','Unexpected source geometry')
        small=image.resize((640,360),Image.BILINEAR)
        a,b=[torch.from_numpy(np.array(t)).view(-1,640,3) for t in (small,image)]
        return torch.cat((a,b))


def unpack(t):
    from fate_oia.transforms import IMAGENET_MEAN,IMAGENET_STD
    check(t.shape[1:]==(1800,640,3) and t.dtype==torch.uint8,'Packed RGB')
    low=t[:,:360].permute(0,3,1,2).float()/255.
    return ((low-IMAGENET_MEAN)/IMAGENET_STD).contiguous(),t[:,360:].reshape(-1,720,1280,3).permute(0,3,1,2)


def select(aa,ar,r):
    # Only predicted reason confidence participates; a missing report is never an input.
    a=aa.reshape(-1,4,144,25).sum(-1);b=ar.reshape(-1,21,144,25).sum(-1)
    mask=F.one_hot(torch.tensor(OWNER,device=a.device),4).to(a).T
    p=r.sigmoid();pred=mask@(b*p.unsqueeze(-1));pred=pred/(mask@p.unsqueeze(-1)).clamp_min(1.e-9)
    # For each action, choose one corroborating and one complementary, non-duplicate region.
    corroborate=(a*pred).sqrt();difference=(a-pred).abs()
    def choose(x,y):
        primary=x.argmax(-1,keepdim=True)
        second=y.scatter(-1,primary,-1.).argmax(-1,keepdim=True)
        return torch.cat((primary,second),-1)
    main=choose(a+pred+corroborate,difference+.25*(a+pred))
    action=choose(a,a);shift=main//16*16+(main%16+8)%16
    fixed=main.new_tensor([[55,72],[56,71],[67,83],[76,92]]).expand_as(main)
    out=torch.stack((main,action,shift,fixed),1)
    check((out[...,0]!=out[...,1]).all() and out.min()>=0 and out.max()<144,'Tile pairing')
    return out


def crops(rgb,ids,size):
    # One aligned 9x16 tile per index; no whole-frame native feature tensor is built.
    check(rgb.shape[1:]==(3,9*size,16*size) and len(ids)==len(rgb),'Tile grid')
    table=rgb.unfold(2,size,size).unfold(3,size,size).permute(0,2,3,1,4,5)
    rows=torch.arange(len(rgb),device=rgb.device).view(-1,1,1,1)
    result=table[rows,ids//16,ids%16].reshape(-1,3,size,size)
    if rgb.dtype==torch.uint8:
        result=result.float()/255.
        result=(result-result.new_tensor([.485,.456,.406])[None,:,None,None])/result.new_tensor([.229,.224,.225])[None,:,None,None]
    return F.interpolate(result,(70,70),mode='bicubic',align_corners=False,antialias=True)


def encode_tiles(net,ids,low,native):
    # Two tiles per action form a 50-token sequence. Keep absolute positions in the original scene.
    n=len(ids);base=net.pos_embed[:,1:].transpose(1,2).reshape(1,384,37,37)
    pos=F.interpolate(base,(45,80),mode='bicubic',align_corners=False,antialias=True)
    pos=pos.reshape(384,9,5,16,5).permute(1,3,2,4,0).reshape(144,25,384)[ids].reshape(-1,50,384)
    x=torch.cat((crops(native,ids,80),crops(low,ids,40)))
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=x.is_cuda):
        z=net.patch_embed.proj(x).flatten(2).transpose(1,2).reshape(-1,50,384)+pos.repeat(2,1,1)
        head=torch.cat((net.cls_token+net.pos_embed[:,:1],net.register_tokens),1)
        state=torch.cat((head.expand(len(z),-1,-1),z),1);features=[]
        for j,layer in enumerate(net.blocks,1):
            state=layer(state)
            if j in PLAN['depths']:features.append(net.norm(state)[:,5:])
    return torch.cat(features,-1).float().reshape(2,n,4,4,50,1152)


def design(net,detail,aux,views,low,native):
    ids=select(aux['aa'],aux['ar'],views[:,4:]);n=len(ids)
    hi,lo=encode_tiles(net,ids,torch.cat((low,low.flip(-1))),torch.cat((native,native.flip(-1))))
    # Both arms have the same query, region identity, token count and contextual partners.
    q=F.layer_norm(detail.aq+detail.cond(aux['c']),(128,))[:,None,:,None]
    c=aux['c'][:,None];m=detail.path
    def summarize(x):
        k,v=detail.kv(x).chunk(2,-1);k=F.layer_norm(k,(128,));v=F.layer_norm(v,(128,))
        a=((q*k).sum(-1)/128**.5).softmax(-1);h=(a.unsqueeze(-1)*v).sum(-2)
        u=m[0](h)+m[1](c)+m[2](h*m[3](c).tanh())
        return F.gelu(F.layer_norm(u,(128,))),h
    hi,h=summarize(hi);lo,l=summarize(lo);d=hi-lo
    features=torch.cat((d,hi[:,:1],lo[:,:1],h[:,:1]-l[:,:1]),1)
    a,f=features.double().chunk(2);x=.75*a+.25*f[:,:,[0,1,3,2]]
    check(x.shape==(n//2,len(ARMS),4,128) and torch.isfinite(x).all(),'Features')
    return x,torch.stack(ids.chunk(2),1).byte(),torch.stack(d.norm(dim=-1).chunk(2),1)


class Probe:
    def __init__(self):self.stats=None;self.n=0

    def add(self,x,z,y):
        x=F.pad(x,(1,0),value=1.).permute(1,2,0,3);p=z.sigmoid().T[None,:,:,None]
        err=y.T[None,:,:,None]-p;g=x.transpose(-1,-2)@torch.cat((x*(p*(1.-p)),err.expand(len(x),-1,-1,-1)),-1)
        self.stats=g if self.stats is None else self.stats+g;self.n+=len(z)

    def solve(self):
        s=self.stats+self.stats[:,PI[:4].tolist()];mu=s[:,:,0,1:-1]/s[:,:,0,:1]
        h=s[:,:,1:,1:]-mu.unsqueeze(-1)*s[:,:,:1,1:];a=h[...,:-1]
        ridge=PLAN['reg']*a.diagonal(dim1=-2,dim2=-1).sum(-1)
        check((ridge>0).all(),'No feature spread')
        w=torch.linalg.solve(a+torch.diag_embed(ridge[...,None].expand_as(mu)),h[...,-1:]).squeeze(-1)
        w=.5*(w+w[:,PI[:4].tolist()]);bias=-(w*mu).sum(-1)
        check(torch.isfinite(w).all() and torch.equal(w[:,2],w[:,3]) and torch.equal(bias[:,2],bias[:,3]),'Mirror sharing')
        return w,bias
