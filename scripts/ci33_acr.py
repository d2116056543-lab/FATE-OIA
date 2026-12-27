"""Training-only condition remix. One bit intervention leaves all other energies fixed."""
import torch
from torch.nn import functional as F
import ci33_increment as diag
from ci33_witness import PLAN as BASE,action_mix,objective as original,read,dual,pair_terms,mapping
from ci29_parent import check

ARMS=('original','no_sep','random','opposed','balanced','lateral','combined')
PLAN=dict(BASE,arms=list(ARMS),seed_mix=737521,remix=.25,extra_parameters=0,primary='balanced',
          controls=['random','opposed'],secondary=['lateral','combined'],mask='same for every remix; no longitudinal silent positives',
          compare='fixed f1, equal-positive TP, subgroup TP, changed addresses and product ablation',
          minimum_action=.7565,minimum_tp=8,minimum_reason=.5045,minimum_raw=.492,minimum_positions=20)


@torch.no_grad()
def donors(y,groups,t):
    n=len(y)//2;labels=y[:n,:4]>0;dev=y.device;gid=groups[:n];r=y[:n,4:]
    owner=F.one_hot(mapping('paired',dev),4).float()
    empty=(r@owner)==0;lim=(r[:,15:]@owner[15:])>0;sup=(r[:,:15]@owner[:15])>0
    side=torch.arange(4,device=dev)>=2;cross=(gid[:,None]!=gid[None,:])[:,:,None]
    gen=torch.Generator(device=dev).manual_seed(PLAN['seed_mix']+t)
    rank=torch.rand(n,n,4,device=dev,generator=gen)
    def draw(candidates):
        mask=cross&candidates[None,:,:];return rank.masked_fill(~mask,-1.).argmax(1),mask.any(1)
    def either(pos,neg):
        i,l=pos;j,k=neg
        coin=torch.rand((n,4),device=dev,generator=gen)<.5
        return torch.where((coin&l)|~k,i,j),l|k
    pos=draw(labels&sup);neg=draw(~labels&lim&side)
    neutral,ok=either(draw(empty&labels),draw(empty&~labels))
    contrary=torch.where(labels,neg[0],pos[0]);can=torch.where(labels,neg[1],pos[1])
    balanced,_=either(pos,neg)
    valid=torch.where(empty,can,ok)
    # Offsets belong only to donor indices: bool + 0 is a LongTensor index, not a mask.
    def expand(u):return torch.cat((u,u[:,diag.PI]))
    def index(u):return torch.cat((u,u[:,diag.PI]+n))
    bank=dict(random=index(draw(torch.ones_like(empty))[0]),opposed=index(torch.where(empty,contrary,neutral)),
              balanced=index(torch.where(empty,balanced,neutral)))
    valid,empty=expand(valid),expand(empty)
    check(valid.dtype==empty.dtype==torch.bool,'Expected boolean donor masks')
    for key,ix in bank.items():
        check(not ((groups[ix]==groups[:,None])&valid).any(),'Source crossing: '+key)
        if key!='random':
            check(not ((empty.gather(0,ix)==empty)&valid).any(),'Empty group mismatch: '+key)
    return bank,valid,empty


def remix(m,s,index):
    c=s['c'].detach().gather(0,index[...,None].expand_as(s['c']))
    q=diag.norm(m.aq+m.cond(c));h,_=read(q,s['k'],s['v'],96)
    hidden=m.path[0](h)+F.linear(c,m.path[1].weight.detach())+m.path[2](h*m.path[3](c).tanh())
    return (F.gelu(diag.norm(hidden))*m.aout).sum(-1)


def balanced_bce(logits,y,empty,valid):
    v=F.binary_cross_entropy_with_logits(logits,y[:,:4],reduction='none')
    mask=torch.stack((valid&empty,valid&~empty));mass=mask.sum((1,2))
    return ((v*mask).sum((1,2))/mass.clamp_min(1)).sum()/(mass>0).sum().clamp_min(1)


def gradients(h,main,extra,s,local,delta,mixed,valid,groups,idx,p):
    f=h['field'];m=h['detail']
    check(valid.any() and (groups[idx][valid]!=groups[:,None].expand_as(idx)[valid]).all(),'Source crossing')
    # Adding one action coefficient to a 16-state energy shifts exactly its marginal logit.
    for a in range(4):
        energy=local['energy'].detach()+(mixed[:,a]-delta[:,a]).detach()[:,None]*f.states[:,a]
        actual=p.mod.addon.marginal(energy,f.states)[:,a]
        torch.testing.assert_close(actual,(local['z'][:,a]+mixed[:,a]-delta[:,a]).detach(),atol=5.e-6,rtol=1.e-5)
    blocked=[s['c'],s['r'],s['energy'],m.path[1].weight,m.rout,m.rq.weight,*f.parameters()]
    leak=torch.autograd.grad(extra,blocked,allow_unused=True,retain_graph=True)
    check(all(v is None or not v.any() for v in leak),'Leaking ACR loss')
    params=dict(query=m.cond[2].weight,product=m.path[2].weight,shared=m.kv.weight,visual=m.path[0].weight)
    def grad(loss):return torch.autograd.grad(loss,list(params.values()),retain_graph=True)
    out={}
    for k,u,v in zip(params,grad(main),grad(extra)):
        check(u.norm()>0 and v.norm()>0,'Inactive path')
        out[k]=dict(cosine=float(F.cosine_similarity(u.flatten(),v.flatten(),dim=0)),
                    relative=float(PLAN['remix']*v.norm()/u.norm()))
    return dict(blocked=True,active=int(valid.sum()),gradients=out)


def objective(p,h,raw,y,g,arm,t,probe):
    if arm=='original':
        return original(p,h,raw,y,g,'paired',True,probe)
    f=h['field'];m=h['detail'];s=diag.extract(p.mod,h,raw,False)
    local,aux,z,both=diag.read(p.mod,h,s,s['live']);field=s['field']
    task=dual.task(p.mod,field,y,f.prior)+dual.task(p.mod,local,y,f.prior,field['z'].detach())
    end=z
    if arm in ('lateral','combined'):
        # Carry the deployed lateral correction in the value but not its terminal gradient.
        lat=both[:,2:4].detach()+(z[:,2:4]-z[:,2:4].detach())
        end=torch.cat((z[:,:2],lat,z[:,4:]),1)
        if probe:
            check(torch.equal(lat,both[:,2:4]),'Lateral write mismatch')
            grad=torch.autograd.grad(end[:,:4].sum(),local['z'],retain_graph=True)[0]
            check(not grad[:,4:].any() and grad[:,:4].norm()>0,'Terminal gradient')
    final=4.*dual.balanced(F.binary_cross_entropy_with_logits(end,y,reduction='none'))+.2*dual.ranking(end,y,g)
    terms,pairs=pair_terms(y,g,field,local,z,aux,'paired')
    main=task+BASE['weight'][0]*final+sum(w*v for w,v in zip(BASE['weight'][1:],terms if arm=='lateral' else terms[:3]))
    if arm in ('no_sep','lateral'):return main,dict(no_sep=arm=='no_sep',lateral=arm=='lateral') if probe else {},pairs
    bank,valid,empty=donors(y,g,t);idx=bank['balanced' if arm=='combined' else arm];mixed=remix(m,s,idx)
    with torch.no_grad():
        c=s['c'];h0=aux['h'];v=m.path[0](h0)+m.path[1](c)+m.path[2](h0*m.path[3](c).tanh())
        delta=(F.gelu(diag.norm(v))*m.aout).sum(-1)
    margin=local['z'][:,:4].detach()-delta+mixed
    extra=balanced_bce(action_mix(margin),y,empty,valid)
    info=gradients(h,main,extra,s,local,delta,mixed,valid,g,idx,p) if probe else {}
    n=len(y)//2;target=y[:,:4].bool();other=target.gather(0,idx);a=valid&empty;b=valid&~empty
    stats=torch.stack([mask[:n].sum(0) for mask in (empty,a,b,a&target,a&other,a&(other!=target),b&other,
                        b&empty.gather(0,idx),a&~empty.gather(0,idx),a&target&other,b&target,b&target&other)])
    return main+PLAN['remix']*extra,info,stats
