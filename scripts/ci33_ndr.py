"""Dense, matched-fidelity scene window. No additional backbone weights."""
import numpy as np
import torch
from torch.nn import functional as F
from ci29_parent import check
from ci30_predicate import PI
from ci33_witness import read
from ci33_grc import combine


ARMS=['native','shadow','fixed','misplaced','action','difference','bypass']
PLAN=dict(primary='native',arms=ARMS,seed=334099,mirror=.25,fit=11646,cal=1312,outer=3124,
          batch=30,window=[15,30],subgrid=[30,60],fixed=[12,25],depths=[3,7,12],cache=False,
          test=False,frozen=True,reg=.01,clip=1.5,shadow='same coordinates on 360x640 preprocessed RGB',
          bypass='all 2x3 spatial bins, mean and max of native-shadow; diagonal Fisher, no KV',
          screen='vs mass on both: native action quota >=4, reason quota >=0, both macros higher, action quota '
                 'beats shadow/misplaced/fixed/action and common net positive; outer action p<.05 vs mass. '
                 'Bypass is only evidence for a new test if A>2 R>0 on both splits; never a promoted model.')


def boxes(aa,ar,z):
    def saliency(a,r):
        p=r.sigmoid();w=.25+4*p*(1.-p)
        grid=(w.unsqueeze(-1)*a).sum(1).reshape(-1,9,16,5,5).transpose(2,3).reshape(-1,45,80)
        x,f=grid.chunk(2);return .5*(x+f.flip(2))
    action=saliency(aa,z[:,:4]);reasons=saliency(ar,z[:,4:]);n=len(action)
    def locate(m):
        i=F.avg_pool2d(m[:,None],(15,30),stride=1).flatten(1).argmax(1)
        return torch.stack((i//51,i%51),1)
    dyn=locate(action+.25*reasons);plain=locate(action);fixed=dyn.new_tensor(PLAN['fixed']).expand(n,2)
    # Pick the more distant horizontal boundary. The other view uses an explicit reflected coordinate.
    wrong=dyn.clone();wrong[:,1]=50*(dyn[:,1]<25).long()
    c=torch.stack((dyn,fixed,wrong,plain),1);mirror=c.clone();mirror[:,:,1]=50-c[:,:,1]
    check(((wrong[:,1]-dyn[:,1]).abs()>=25).all(),'Misplaced window')
    return torch.cat((c,mirror))


def crop(rgb,box,pitch):
    check(rgb.shape==(len(box),3,45*pitch,80*pitch),'Full RGB geometry')
    b=torch.arange(len(rgb),device=rgb.device)[:,None,None]
    y=box[:,0,None,None]*pitch+torch.arange(15*pitch,device=rgb.device)[None,:,None]
    x=box[:,1,None,None]*pitch+torch.arange(30*pitch,device=rgb.device)[None,None,:]
    v=rgb.permute(0,2,3,1)[b,y,x].permute(0,3,1,2).contiguous()
    if v.dtype==torch.uint8:
        v=v.float()/255.
        v=(v-v.new_tensor([.485,.456,.406])[None,:,None,None])/v.new_tensor([.229,.224,.225])[None,:,None,None]
    return v


def features(net,rgb,box,pitch):
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=rgb.is_cuda):
        h=net.prepare(crop(rgb,box,pitch),size=(30,60));out=[]
        for j,block in enumerate(net.blocks,1):
            h=block(h)
            if j in PLAN['depths']:out.append(net.norm(h)[:,5:])
    return torch.cat(out,-1).float()


def positions(geo,box):
    g=geo.reshape(9,16,5,5,6).transpose(1,2).reshape(45,80,6)
    y=box[:,0,None,None]+torch.arange(30,device=box.device)[None,:,None]//2
    x=box[:,1,None,None]+torch.arange(60,device=box.device)[None,None,:]//2
    return g[y,x].flatten(1,2)


def describe(detail,geo,qa,qr,raw,box):
    k,v=detail.kv(raw).chunk(2,-1);k=F.layer_norm(k+detail.pos(positions(geo,box)),(128,));v=F.layer_norm(v,(128,))
    a,_=read(qa,k,v-v.mean(1,keepdim=True),96);r,_=read(qr,k,v,48)
    return combine(torch.cat((a,r),1).double())


def pool_difference(diff):
    x=diff.reshape(-1,2,15,3,20,1152).transpose(2,3).flatten(3,4)
    u=torch.stack((x.mean(3),x.amax(3)),3);a,f=u.chunk(2)
    return (.75*a+.25*f.flip(2)).double().flatten(1)


def design(net,head,aux,field,z,low,high):
    m=head['detail'];geo=head['field'].geo;box=boxes(aux['aa'],aux['ar'],z);n=len(low)
    qa=F.layer_norm(m.aq+m.cond(aux['c']),(128,));qr=F.layer_norm(m.rq(field.tanh()).reshape(2*n,21,128),(128,))
    x={};high=torch.cat((high,high.flip(-1)));low=torch.cat((low,low.flip(-1)))
    def take(v,j):return describe(m,geo,qa,qr,v,box[:,j])
    hi=features(net,high,box[:,0],16);lo=features(net,low,box[:,0],8)
    x['native']=take(hi,0);x['shadow']=take(lo,0);x['difference']=x['native']-x['shadow']
    diff=hi-lo;pooled=pool_difference(diff)
    def levels(t):return t.reshape(2*n,1800,3,384).transpose(1,2).flatten(2)
    a,f,d=map(levels,(hi,lo,diff));geo_diag=torch.stack((d.norm(dim=2)/f.norm(dim=2).clamp_min(1.e-6),
                                                          F.cosine_similarity(a,f,dim=2)),2)
    del a,f,d,hi,lo,diff
    for j,key in enumerate(('fixed','misplaced','action'),1):x[key]=take(features(net,high,box[:,j],16),j)
    check(all(t.shape==(n,25,128) and torch.isfinite(t).all() for t in x.values()),'Window observations')
    return x,pooled,torch.stack(box.chunk(2),1).byte(),torch.stack(geo_diag.chunk(2),1)


def reflect(x):return x.reshape(-1,2,3,2,1152).flip(2).reshape_as(x)


class Diagonal:
    """Fit all 13,824 raw descriptors without a disk cache or 25 dense 13,824^2 matrices."""
    def __init__(self):self.s=None;self.n=0

    def add(self,x,z,y):
        p=z.sigmoid();h=(p*(1.-p)).T;e=(y-p).T
        s=[h.sum(1,True),e.sum(1,True),h@x,h@x.square(),e@x]
        self.s=s if self.s is None else [a+b for a,b in zip(self.s,s)];self.n+=len(x)

    def solve(self):
        # Shared left/right readout in reflected spatial coordinates. Longitudinal weights are symmetric.
        s=[a+(a if i<2 else reflect(a))[PI.tolist()] for i,a in enumerate(self.s)]
        w,e,u,q,g=s;mu=u/w;v=(q-mu*u).clamp_min(0);lam=PLAN['reg']*v.sum(1,True)
        check((lam>0).all(),'No signal in raw features')
        coef=(g-e*mu)/(v+lam);bias=-(coef*mu).sum(-1)
        torch.testing.assert_close(coef,reflect(coef)[PI.tolist()],atol=1.e-9,rtol=1.e-8)
        check(torch.isfinite(coef).all() and torch.isfinite(bias).all(),'Invalid bypass')
        return coef,bias
