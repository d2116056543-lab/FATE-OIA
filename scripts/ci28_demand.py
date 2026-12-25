"""Split-track active readout. Loaded by the frozen-protocol ci28_credit driver."""
import copy
import math
import argparse
import importlib.util
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


DESIGN=dict(arms=['open','route','live'],epochs=[0.,1.,1.,1.],budget=[8,8],probe=8,
    risk_reason=4.,ranking=.2,first=.2,reject=.1,route=.25,affinity=.25,dead=.002,
    init_temperature=[2.5,1.],empty_mass=50.,gradient='reason to action forward only',
    controls='shared initial values, no feedback vs route only vs route plus gate')


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def join(a,r):
    return torch.cat((a[:,:4],r,a[:,4:]),1)


def marginal(energy,states):
    e=energy.unsqueeze(-1)
    return (torch.logsumexp(e.masked_fill(states==0,-torch.inf),-2)-
            torch.logsumexp(e.masked_fill(states==1,-torch.inf),-2))


def center(z,b):
    return torch.tanh(.5*(z.detach()-b))


class Track(nn.Module):
    def __init__(self,base,idx,reason):
        super().__init__()
        self.query=nn.Parameter(base.query.detach()[:,idx].clone())
        for name in ('layers','readout'):
            self.register_parameter(name,nn.Parameter(getattr(base,name).detach()[idx].clone()))
        self.key=nn.Parameter(base.key.detach().clone())
        self.loc=nn.Parameter(base.loc.weight.detach()[idx].clone())
        self.value=copy.deepcopy(base.value)
        self.temp=nn.Parameter(torch.full((len(idx),),math.log(math.expm1(.65)))) if reason else None

    def forward(self,raw,geo):
        w=(self.query@self.key).transpose(0,1)*self.layers.softmax(-1)[:,:,None]
        s=F.linear(raw,w.flatten(1)/8.)+F.linear(geo,self.loc)
        tau=2.5 if self.temp is None else F.softplus(self.temp)+.35
        a=(s/tau).transpose(1,2).softmax(-1)
        nodes=self.value(a@raw)
        return (nodes*self.readout).sum(-1),a.reshape(len(raw),a.size(1),144,25).sum(-1),nodes


class Field(nn.Module):
    def __init__(self,base):
        super().__init__()
        for k in ('prior','signs','states','cross','geo'):
            self.register_buffer(k,getattr(base,k).clone())
        self.a=Track(base,[0,1,2,3,25,26,27,28],False)
        self.r=Track(base,list(range(4,25)),True)
        for k in ('bias','combos','residual','factor','interact'):
            setattr(self,k,copy.deepcopy(getattr(base,k)))

    def forward(self,raw):
        fine=raw.flatten(1,2)
        a,aa,n=self.a(fine,self.geo)
        r,ar,_=self.r(fine,self.geo)
        r=r+self.bias
        vis=a[:,:4]+a[:,4:]@self.residual.T
        support=center(r,self.prior[4:].logit())@(self.signs*F.softplus(self.factor)).T
        energy=(vis+support)@self.states.T+self.interact(n[:,:4].mean(1))@self.cross.T+self.combos
        z=torch.cat((marginal(energy,self.states),r),1)
        # Equal spatial mass for the two tracks; the reason maximum preserves a localized peak.
        peak=ar.amax(1)
        foot=.5*aa[:,:4].mean(1)+.5*peak/peak.sum(1,keepdim=True)
        return dict(z=z,energy=energy,att=join(aa,ar),foot=foot)


class Local(nn.Module):
    def __init__(self,base,idx):
        super().__init__()
        self.proj=copy.deepcopy(base.proj)
        self.decode=copy.deepcopy(base.decode)
        self.query=nn.Parameter(base.query.detach()[idx].clone())
        self.weight=nn.Parameter(base.weight.detach()[idx].clone())
        self.empty=nn.Parameter(torch.full((2,len(idx)),math.log(50.)))

    def content(self,v):
        k,t=self.proj(v).split((64,96),-1)
        t=t-t[:,:,:1]
        t=t-t.mean(2,keepdim=True)
        p=(F.linear(k,self.query)/8.).transpose(2,3).clamp(-16,16).exp()
        return p@t,p.sum(-1)

    def pool(self,parts,stage,probe=None):
        if probe is None:
            n,z=[t.sum(1) for t in parts]
        else:
            # Never subtract a dominant exponential from a rounded sum.
            n,z=[self.replaced_sum(t,v) for t,v in zip(parts,probe)]
        empty=self.empty[stage].exp()
        e=n/(z+empty).unsqueeze(-1)
        return (self.decode(e).tanh()*self.weight).sum(-1),empty/(z+empty)

    @staticmethod
    def replaced_sum(t,v):
        b,k=t.shape[:2]
        ids=torch.eye(k,dtype=torch.bool,device=t.device).view(1,k,k,*([1]*(t.ndim-2)))
        return torch.where(ids,v[:,None],t[:,None]).reshape(b*k,k,*t.shape[2:]).sum(1).view(b,k,*t.shape[2:])


class Reader(nn.Module):
    def __init__(self,base):
        super().__init__()
        for k in ('prior','signs','states','geo'):
            self.register_buffer(k,getattr(base,k).clone())
        self.a=Local(base,[0,1,2,3,25,26,27,28])
        self.r=Local(base,list(range(4,25)))
        for k in ('residual','factor','context','geom','route'):
            setattr(self,k,copy.deepcopy(getattr(base,k)))
        self.aff=nn.Parameter(torch.randn(25,48))
        self.demand=nn.Parameter(torch.tensor([1.5,.6,1.,.8,-1.4]).repeat(25,1))

    def content(self,v):
        return self.a.content(v),self.r.content(v)

    def demand_state(self,x,pred,null):
        z=pred['z'].detach()
        p=z.sigmoid()
        u=4*p*(1.-p)
        d=(z-x['z']).abs().tanh()
        m=self.signs.abs()
        missing=null.detach()
        c=torch.cat(((missing[:,4:]@m.T)/m.sum(1).clamp_min(1.),(u[:,:4]@m)*(1-p[:,4:])),1)
        inputs=torch.stack((u,missing,d,c,torch.ones_like(u)),2)
        return (inputs*self.demand).sum(2).sigmoid()

    def choose(self,x,means,first,d,scale):
        code=self.context(means)+self.geom(self.geo)
        base=(code*self.route(x['z'].tanh())[:,None]).sum(-1)/math.sqrt(48.)
        aff=F.linear(code,self.aff)/math.sqrt(48.)
        # Normalize separately to keep 21 reason slots from swallowing four action slots.
        w=torch.cat((.5*F.normalize(d[:,:4],p=1,dim=1),.5*F.normalize(d[:,4:],p=1,dim=1)),1)
        gain=(F.softplus(aff)*w[:,None]).sum(-1)
        s=base+scale*gain
        return s.scatter(1,first,-torch.inf),aff

    def update(self,x,parts,stage,gate=None,probe=None,factor=True):
        a,ma=self.a.pool(parts[0],stage,None if probe is None else probe[0])
        dr,mr=self.r.pool(parts[1],stage,None if probe is None else probe[1])
        direct=a[...,:4]+a[...,4:]@self.residual.T
        energy=x['energy']
        r=x['z'][:,4:]
        if probe is not None:
            energy,r=energy[:,None],r[:,None]
            if gate is not None:
                gate=gate[:,None]
        if gate is not None:
            direct=direct*gate[...,:4]
            dr=dr*gate[...,4:]
        b=self.prior[4:].logit()
        support=(center(r+dr,b)-center(r,b))@(self.signs*F.softplus(self.factor)).T
        joint=energy+(direct+(support if factor else 0.))@self.states.T
        z=torch.cat((marginal(joint,self.states),r+dr),-1)
        return dict(z=z,energy=joint,null=torch.cat((ma[...,:4],mr),-1))


def build(ex,ex_path,prior,freq,signs):
    base=ex.branches(prior,freq,signs)['one']
    net=nn.ModuleDict(dict(field=Field(base['field']),reader=Reader(base['reader'])))
    return nn.ModuleDict({k:copy.deepcopy(net) for k in DESIGN['arms']})


def plan(ex,net,raw,means,route,gate):
    g=net['field'](raw)
    x={k:v.detach() for k,v in g.items()}
    a=net['reader']
    i=x['foot'].topk(8,1).indices
    p=a.update(x,a.content(ex.pick(raw,i)),0)
    d=a.demand_state(x,p,p['null'])
    s,aff=a.choose(x,means,i,d,route)
    j=s.topk(8,1).indices
    mask=1.+gate*(1.5*d.detach()-.75)
    parts=a.content(ex.pick(raw,j))
    out=a.update(p,parts,1,mask)
    return g,x,i,j,p,d,s,aff,mask,parts,out


def buckets(net):
    f,a=net['field'],net['reader']
    rg=[*f.r.parameters(),f.bias]
    rl=list(a.r.parameters())
    router=[*a.context.parameters(),*a.route.parameters(),*a.geom.parameters(),a.aff,a.demand]
    ids={id(p) for p in rg+rl+router}
    return [[p for p in f.parameters() if id(p) not in ids],rg,[p for p in a.parameters() if id(p) not in ids],rl,router]


def losses(pred,y,prior):
    z=pred['z']
    k=(y[:,:4].long()*(1<<torch.arange(4,device=y.device))).sum(1)
    if z.ndim==3:
        y=y[:,None].expand_as(z)
        k=k[:,None].expand(-1,z.shape[1])
    ce=-pred['energy'].log_softmax(-1).gather(-1,k[...,None]).squeeze(-1)
    w=((1.-prior[4:])/prior[4:]).sqrt().clamp(1,5)
    r=F.binary_cross_entropy_with_logits(z[...,4:]+w.log(),y[...,4:],pos_weight=w,reduction='none')
    a=F.binary_cross_entropy_with_logits(z[...,:4],y[...,:4],reduction='none')
    return ce+4*r.mean(-1),torch.cat((a,r),-1)


def utility(before,after,noise_before,noise_after):
    # Positive credit means retaining the current cell is better than the candidate.
    gain=after-before[:,None]
    radius=(noise_after-noise_before[:,None]).abs()+DESIGN['dead']
    return gain.sign()*F.relu(gain.abs()-radius)


def pair_loss(gain,difference):
    weight=gain.abs()
    return (weight*F.softplus(-gain.sign()*difference)).sum((0,1))/weight.sum((0,1)).clamp_min(1.e-6)


def train(ex,name,net,raw,means,y,donor,noise,ep,test):
    a=net['reader']
    u=float(ep>0 and name!='open')
    v=float(ep>0 and name=='live')
    g,x,i,j,p,d,s,aff,mask,parts,out=plan(ex,net,raw,means,u,v)
    ids=(s.detach().scatter(1,j,-torch.inf)*.5+noise).topk(8,1).indices
    foreign=a.content(raw[donor[:,None],j])
    wrong=a.update(p,foreign,1,mask)
    with torch.no_grad():
        alt=a.content(ex.pick(raw,ids))
        swapped=a.update(p,parts,1,mask,alt)
        other=a.content(raw[donor[:,None],ids])
        wrong_swap=a.update(p,foreign,1,mask,other)
        risks=[losses(t,y,a.prior) for t in (out,swapped,wrong,wrong_swap)]
        joint,label=[utility(*q) for q in zip(*risks)]
    route=pair_loss(joint,s.gather(1,j)-s.gather(1,ids))
    al=pair_loss(label,ex.pick(aff,j)-ex.pick(aff,ids))
    affinity=.5*(al[:4].mean()+al[4:].mean())
    delta=out['z']-p['z']
    bad=wrong['z']-p['z']
    reject=F.relu(bad.abs()-.15*delta.detach().abs()).square().mean()+.04*bad.square().mean()
    main=losses(g,y,a.prior)[0].mean()+.20*ex.ranking(g['z'],y)
    local=losses(out,y,a.prior)[0].mean()+.20*ex.ranking(out['z'],y,focus=x['z'])
    local=local+.20*losses(p,y,a.prior)[0].mean()+.1*reject
    if test:
        check(not (torch.cat((i,j),1)[:,:,None]==ids[:,None]).any(),'Probe collision')
        check(torch.autograd.grad(local,s,retain_graph=True,allow_unused=True)[0] is None,'Selection shortcut')
        gradients=torch.autograd.grad(route,[s,a.demand],retain_graph=True)
        check((gradients[0].gather(1,ids)*joint>=0).all(),'Reversed utility')
        check(bool(gradients[1].norm()>0)==bool(u),'Demand gradient')
    return main+local+.25*(route+affinity),torch.stack((main.detach(),local.detach(),route.detach(),affinity.detach(),
           (joint!=0).float().mean(),(label!=0).float().mean(),mask.mean(),d.detach().mean()))


def check_paths(ex,model,raw,y):
    reference=None
    checks={}
    for name,net in model.items():
        groups=buckets(net)
        ids=[id(p) for ps in groups for p in ps]
        check(len(set(ids))==len(ids)==len(list(net.parameters())),'Clipping groups overlap or omit parameters')
        g,x,i,j,p,_,s,_,mask,parts,out=plan(ex,net,raw,raw.mean(2),0.,0.)
        if reference is None:
            reference=out['z'].detach()
        check(torch.equal(reference,out['z']),'Initialization mismatch')
        a=net['reader']
        field=net['field']
        k=(y[:,:4].long()*(1<<torch.arange(4,device=y.device))).sum(1)
        ce=sum(F.cross_entropy(o['energy'],k) for o in (g,out))
        grads=torch.autograd.grad(ce,[field.r.readout,a.r.weight,field.factor,a.factor],retain_graph=True,allow_unused=True)
        check(all(v is None or not bool(v.abs().sum()) for v in grads[:2]) and all(v.norm()>0 for v in grads[2:]),'Gradient bridge')
        other=torch.autograd.grad(sum(losses(o,y,a.prior)[0].mean() for o in (g,out)),[field.r.readout,a.r.weight])
        check(all(q.norm()>0 for q in other),'Disconnected reasons')
        with torch.no_grad():
            alt=s.scatter(1,j,-torch.inf).topk(8,1).indices
            probe=a.content(ex.pick(raw,alt))
            batch=a.update(p,parts,1,mask,probe)
            previous=Local.replaced_sum
            try:
                Local.replaced_sum=staticmethod(lambda t,v:t.sum(1,keepdim=True)-t+v)
                prior_batch=a.update(p,parts,1,mask,probe)
            finally:
                Local.replaced_sum=staticmethod(previous)
            err=0.
            old_err=0.
            for t in range(8):
                cand=j.clone()
                cand[:,t]=alt[:,t]
                single=a.update(p,a.content(ex.pick(raw,cand)),1,mask)
                err=max(err,float((single['z']-batch['z'][:,t]).abs().max()))
                old_err=max(old_err,float((single['z']-prior_batch['z'][:,t]).abs().max()))
            check(err<3.e-5,f'Batched exchange mismatch: direct={err}, subtract={old_err}, tf32={torch.backends.cuda.matmul.allow_tf32}')
        checks[name]=dict(separate=True,equal=True,swap_error=err,subtract_error=old_err,reason_grad=[float(q.norm()) for q in other])
    return checks


@torch.no_grad()
def view(ex,model,raw,groups=None):
    means=raw.mean(2)
    result={}
    for name,net in model.items():
        g,x,i,j,p,d,s,_,mask,parts,out=plan(ex,net,raw,means,float(name!='open'),float(name=='live'))
        result.update({name:out['z'],name+'_g':g['z'],name+'_first':p['z']})
        if name!='live':
            continue
        check(groups is not None,'Donor check needs groups')
        a=net['reader']
        dist=torch.cdist(x['z'].sigmoid(),x['z'].sigmoid()).masked_fill(groups[:,None]==groups[None,:],torch.inf)
        check(torch.isfinite(dist.min(1).values).all(),'No donor')
        donor=dist.argmin(1)
        wrong=a.update(x,a.content(raw[donor[:,None],i]),0)
        wrong_d=a.demand_state(x,wrong,wrong['null'])
        def choose(demand,level):
            return a.choose(x,means,i,demand,level)[0].topk(8,1).indices
        def read(ids):
            return a.update(p,a.content(ex.pick(raw,ids)),1,mask)['z']
        no_ids=choose(d,0.)
        wrong_ids=choose(wrong_d,1.)
        equal_ids=choose(torch.ones_like(d),1.)
        flat=ex.pick(raw,j).mean(2,keepdim=True).expand(-1,-1,25,-1)
        check(torch.equal(a.update(p,a.content(flat),1,mask)['z'],p['z']),'Second read has a shortcut')
        rand=torch.arange(144,device=raw.device,dtype=torch.long)[None]
        scramble=(rand*53+i[:,0:1]*71+31)%144
        random_ids=scramble.scatter(1,i,-1).topk(8,1).indices
        result.update(anchors=i,chosen=j,donor_group=groups[donor],no_route_ids=no_ids,wrong_route_ids=wrong_ids,
            no_route=read(no_ids),wrong_route=read(wrong_ids),equal_demand=read(equal_ids),uniform_ids=equal_ids,
            no_gate=a.update(p,parts,1)['z'],no_second_factor=a.update(p,parts,1,mask,factor=False)['z'],
            shifted=read(random_ids),wrong_second=a.update(p,a.content(raw[donor[:,None],j]),1,mask)['z'],
            need_mean=d.mean(1),need_sd=d.std(1),response=(out['z']-p['z']).abs().mean(1))
    return result


def run(root,source,exchange,driver,resume):
    from fate_oia.engine.ci26_base import file_sha256
    import msvcrt
    check(file_sha256(driver)=='98bb5f862a6cdd973df42cfa4afa8a483163730b6a70b46c161992fa2e0c2d32','Driver hash')
    spec=importlib.util.spec_from_file_location('credit_driver',driver)
    control=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(control)
    original=control.predict
    # The immutable credit driver does not pass IDs to its readout. Pass only group IDs for donor controls.
    def predict(root,tag,model,ex,ref,dino,loader,ds,ids,groups,reader):
        offset=0
        def forward(ex,model,raw):
            nonlocal offset
            selected=ids[offset:offset+len(raw)]
            offset+=len(raw)
            return reader(ex,model,raw,torch.as_tensor(groups[selected],device=raw.device))
        sha=original(root,tag,model,ex,ref,dino,loader,ds,ids,groups,forward)
        check(offset==len(ids),'Group index mismatch')
        return sha
    control.predict=predict
    root.mkdir(exist_ok=resume)
    with (root/'lock').open('a+b') as fp:
        fp.seek(0)
        msvcrt.locking(fp.fileno(),msvcrt.LK_NBLCK,1)
        control.run(root,source,exchange,resume,Path(__file__))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for k in ('root','source','exchange','driver'):
        parser.add_argument('--'+k,type=Path,required=True)
    parser.add_argument('--resume',action='store_true')
    run(**vars(parser.parse_args()))
