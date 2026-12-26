"""Directed road interfaces select raw DINO cells; neither labels nor a second model vote."""
import torch
from torch import nn
import torch.nn.functional as F
from ci29_parent import check
from ci32_route import TARGETS, decode

TRAIN = ('real','plain','displaced','coarse','no_pair')
CONTROLS = ('plain','displaced','swap','coarse','no_pair')
EPOCHS, LR, K = 2, .00065, 24
PROBES = ('proj.0.weight','proj.1.weight','proj.2.weight','query','pos.weight','head.0.weight','head.2.weight')


def fields(q):
    road,alt,car,line,_,_,_,ped=q.unbind(-1)
    d=road[:,:,2:]-road[:,:,:-2]
    # Clamped horizontal derivatives and outward-only dilation, never wrap at the image border.
    d=torch.cat((road[:,:,1:2]-road[:,:,:1],d,road[:,:,-1:]-road[:,:,-2:-1]),-1)
    edge=torch.stack((d.relu(),(-d).relu()),1)
    near=F.max_pool2d(edge,(1,5),stride=1,padding=(0,2))
    left,right=edge.unbind(1)
    offsets=torch.stack((F.pad(left,(0,10))[...,1:].unfold(-1,10,1),
                         F.pad(right,(10,0))[...,:-1].unfold(-1,10,1).flip(-1)),1)
    peak,index=offsets.max(-1)
    outer=peak*(1.-road[:,None]); occ=(car+ped-car*ped)[:,None]
    seam=edge+.5*line[:,None]*near
    maps=torch.stack((seam,outer*occ,outer*alt[:,None]*(1.-occ)),2)
    dist=(index.float()+1.)/10.
    return maps,torch.stack((torch.zeros_like(dist),dist,dist),2)


def fixed(q):
    y=torch.arange(45,device=q.device).float()[:,None]
    x=torch.arange(80,device=q.device).float()-39.5
    d=x[None,:]*q.new_tensor([-1.,1.])[:,None,None]-(3.+(y-21.).clamp_min(0)*1.02)
    maps=torch.stack([torch.exp(-.5*(((d-a)/s)**2+((y-b)/7.)**2))
                      for a,s,b in [(0.,1.2,34.),(4.,3.,28.),(6.,3.,36.)]],1)
    return (maps[None].expand(len(q),-1,-1,-1,-1),
            (d/10.).clamp(0.,1.)[None,:,None].expand(len(q),-1,3,-1,-1))


def select(pair):
    maps,dist=pair
    weight,loc=maps.flatten(-2).topk(K,-1)
    y,x=loc//80,loc%80
    rel=dist.flatten(-2).gather(-1,loc)
    ids=((y//5)*16+x//5)*25+(y%5)*5+x%5
    return weight,ids,torch.stack((rel,y.float()/44.),-1)


@torch.no_grad()
def guide(raw,spatial):
    q=spatial['real'](raw).sigmoid()
    address=select(fields(q))
    return dict(real=address,plain=select(fixed(q)),displaced=select(fields(spatial['displaced'](raw).sigmoid())),
                coarse=address,no_pair=address)


class Route(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj=nn.ModuleList([nn.Linear(384,32,bias=False) for _ in range(3)])
        self.pos=nn.Linear(2,96,bias=False)
        self.query=nn.Parameter(torch.randn(3,2,96)*.5)
        self.head=nn.Sequential(nn.Linear(576,96,bias=False),nn.GELU(),nn.Linear(96,4,bias=False))
        nn.init.normal_(self.head[-1].weight,std=.012)

    def forward(self,raw,addr,coarse=False,drop=None):
        w,idx,xy=addr
        bank=raw.mean(2) if coarse else raw.flatten(1,2)
        v=bank[torch.arange(len(raw),device=raw.device)[:,None,None,None],idx//25 if coarse else idx]
        h=torch.cat([u(t) for u,t in zip(self.proj,v.split(384,-1))],-1)
        h=F.layer_norm(h+self.pos(xy),(96,))
        logits=self.query[None,None]@h.transpose(-1,-2)/(96**.5)+w.clamp_min(1.e-6).log().unsqueeze(-2)
        if drop is not None: logits=logits.masked_fill(drop[0],-1.e4)
        evidence=logits.softmax(-1)@h
        evidence=evidence*torch.tanh(w.sum(-1)/2.)[...,None,None]
        flat=evidence.flatten(2)
        if drop is not None: flat=flat*drop[1]
        return .6*torch.tanh(self.head(flat)/.6)


@torch.no_grad()
def prepare_loss(g,z,meta,names):
    # Condition training on the one-view version of the deployed signed score.
    prior=z.new_tensor(meta['prior'])[:4]
    w=z.new_tensor(meta['edges'])
    a=z[:,:4]; r=z[:,4:]
    dr=(F.logsigmoid(a)-prior.log())@w.relu()+(F.logsigmoid(-a)-torch.log1p(-prior))@(-w).relu()
    g['base']=torch.cat((a+F.softplus(r)@w.T,r+dr),1)[:,TARGETS]
    indices=torch.tensor(TARGETS,device=z.device)
    g['margin']=g['base']-z.new_tensor(meta['tau']).logit()[indices]
    groups=[s.split('_')[0] for s in names]
    g['different']=torch.tensor([[s!=t for t in groups] for s in groups],device=z.device)
    mask=torch.rand(len(z),2,3,1,K,device=z.device)<.25
    mask[...,0]=False
    g['drop']=(mask,(torch.rand(len(z),2,576,device=z.device)>.30).float()/.70)


def objective(h,raw,z,y,g,key):
    delta=h(raw,g[key],coarse=key=='coarse',drop=g['drop'])
    label=y[:,TARGETS].float()
    logits=g['base']+delta
    bce=F.binary_cross_entropy_with_logits(logits,label,reduction='none')
    loss=.5*(bce[:,:,0].mean()+bce[:,:,1:].mean())+.035*delta.square().mean()
    if key=='no_pair': return loss
    margin=g['margin']; local=margin+delta
    close=(margin[:,None]-margin[None,:]).abs()<=.4
    use=close & (label[:,None]>label[None,:]) & g['different'][:,:,None,None] & (margin[:,None].abs()<2.5)
    rank=F.softplus(local[None,:]-local[:,None])
    inter=(rank*use).sum((0,1,2))/use.sum((0,1,2)).clamp_min(1)
    d=label[:,0]-label[:,1]
    intra=(F.softplus((local[:,1]-local[:,0])*d)*d.abs()).sum(0)/d.abs().sum(0).clamp_min(1.)
    return loss+.18*(.70*inter+.30*intra).mean()


@torch.no_grad()
def intervene(nets,raw,z,spatial):
    g=guide(raw,spatial)
    out={k:nets[k](raw,g[k],coarse=k=='coarse') for k in TRAIN}
    h=nets['real']; address=g['real']
    out['swap']=h(raw,tuple(t.flip(1) for t in address))
    out['fixed']=h(raw,g['plain'])
    out['blur']=h(raw,address,coarse=True)
    out['off']=torch.zeros_like(out['real'])
    for i,name in enumerate(('seam','occ','gap')):
        w,idx,xy=address
        weight=w.clone(); weight[:,:,i]=0.
        out['without_'+name]=h(raw,(weight,idx,xy))
    return out


@torch.no_grad()
def smoke(net):
    from fate_oia.engine.ci26_base import console
    device=next(net.parameters()).device
    q=torch.rand(2,45,80,8,device=device)
    for fn in (fields,fixed):
        a,s=fn(q); b,t=fn(q.flip(2))
        torch.testing.assert_close(a,b.flip((1,4)))
        torch.testing.assert_close(s,t.flip((1,4)))
    example=torch.zeros_like(q); example[:,:,30:50,0]=1.
    example[:,:,20:60,2]=1.; directed=fields(example)[0]
    check(directed[:,0,1,:,22].min()>0 and directed[:,0,1,:,55].max()==0 and
          directed[:,1,1,:,55].min()>0 and directed[:,1,1,:,22].max()==0,'Dilation direction')
    raw=torch.randn(2,144,25,1152,device=device)
    addr=select(fields(q)); v=net(raw,addr)
    check(net(raw,select(fields(torch.zeros_like(q)))).abs().max()==0,'Empty address leaked')
    check((v-net(raw,addr,True)).abs().max()>1.e-5,'Granularity insensitive')
    check((v-net(raw,select(fixed(q)))).abs().max()>1.e-5,'Address insensitive')
    torch.testing.assert_close(v[:1],net(raw[:1],tuple(x[:1] for x in addr)))
    grid=raw.view(2,9,16,5,5,-1).transpose(2,3).reshape(2,45,80,-1)
    mirrored=grid.flip(2).reshape(2,9,5,16,5,-1).transpose(2,3).reshape_as(raw)
    torch.testing.assert_close(v,net(mirrored,select(fields(q.flip(2)))).flip(1),atol=2.e-5,rtol=2.e-5)
    console('verified interfaces, direction, native layout, mirrors, fallback and batch independence')
