"""Disjunctive paths for lateral actions. Weak labels are training targets, never inputs."""
import argparse
import copy
import importlib.util
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


ARMS = ('linear', 'logic', 'masked', 'dc')
STEPS = 389
DESIGN = dict(epochs=4, warmup=1, ramp='second epoch', lr=.00075, wd=.03, rank=.20, weight=.25, slots=10, levels=[3,7,11],
              projection='8+2; original 4-column residual GEMM and signed support; singleton energy witnesses',
              frozen=True, geometry='same as base', reason='detached shared predictor',
              controls='algebra x fit-only masked supervision, exact historical base',
              selection='epoch 4, calibration only, no test', factors=['positive','availability','blocking'])


def labels(y):
    dy = y[:,2:4].bool()
    t,b = y[:,13:].reshape(-1,2,2,3).bool().any(-1).unbind(1)
    u = ~t & ~b
    pos = torch.stack((t & dy, u & dy, ~t & b & ~dy),-1)
    neg = torch.stack((~dy & ~t, u & ~dy, u & dy),-1)
    return pos,neg


def statistics(y):
    p,n = labels(y)
    return dict(n=len(y),positive=p.sum(0).tolist(),negative=n.sum(0).tolist())


def combine(v,logical):
    t,g,h = v.unbind(-1)
    if not logical:
        return t+g-h
    # Center the union at 0.5 for zero inputs instead of introducing a 0.625 prior.
    second = -torch.logsumexp(torch.stack((-g,h,h-g),-1),-1)
    return torch.logaddexp(t-math.log(2.),second+F.softplus(t-math.log(2.)))


class ThreePath(nn.Module):
    def __init__(self,head,y):
        super().__init__()
        self.track = copy.deepcopy(head.a)
        for key,axis in [('query',1),('layers',0),('loc',0),('readout',0)]:
            x = getattr(self.track,key).detach()
            extra = x.narrow(axis,2,2).clone()
            if key=='query':
                nn.init.normal_(extra)
            elif key=='readout':
                nn.init.zeros_(extra)
            setattr(self.track,key,nn.Parameter(torch.cat((x,extra),axis)))
        self.interact = copy.deepcopy(head.interact)
        self.combos = copy.deepcopy(head.combos)
        self.factor = copy.deepcopy(head.factor)
        self.forward_res = nn.Parameter(head.residual.detach()[:2].clone())
        self.register_buffer('lateral_res',head.residual.detach()[2:].clone())
        self.offset = nn.Parameter(torch.zeros(2,3))
        self.private = nn.Parameter(torch.zeros(2,3))
        p,n = [v.sum(0).float() for v in labels(y)]
        if not ((p>0)&(n>0)).all():
            raise ValueError('An unsupported visual factor')
        self.register_buffer('weight',(n/p).sqrt().clamp(1.,5.))
        self.register_buffer('rate',(p+n)/len(y))

    def masked_loss(self,v,y):
        pos,neg = labels(y)
        loss = F.binary_cross_entropy_with_logits(v+self.private,pos.float(),pos_weight=self.weight,reduction='none')
        return ((pos|neg)*loss/self.rate).mean()

    def read(self,x,geo):
        # Preserve the 8-query GEMM of the frozen control. An appended pair can change the CUDA kernel.
        t=self.track
        outputs=[]
        for part in (slice(0,8),slice(8,10)):
            w=(t.query[:,part].contiguous()@t.key).transpose(0,1)*t.layers[part].softmax(-1)[:,:,None]
            s=F.linear(x,w.flatten(1)/8.)+F.linear(geo,t.loc[part])
            att=(s/2.5).transpose(1,2).softmax(-1)
            nodes=t.value(att@x)
            outputs.append(((nodes*t.readout[part]).sum(-1),nodes))
        return tuple(torch.cat(v,1) for v in zip(*outputs))

    def forward(self,d,head,raw,r,logical,progress=1.,legacy=False):
        if legacy:
            a,_,nodes = self.track(raw.flatten(1,2),head.geo)
        else:
            a,nodes = self.read(raw.flatten(1,2),head.geo)
        # Materialize the original leading dimension, not a strided view into ten columns.
        core = a[:,:8].contiguous()
        pair = self.interact(nodes[:,:8].contiguous()[:,:4].mean(1))
        joint = pair@head.cross.T+self.combos
        res = core[:,4:]@torch.cat((self.forward_res,self.lateral_res)).T
        front = core[:,:2]+res[:,:2]
        v = torch.stack((core[:,2:4],res[:,2:],a[:,8:10]),-1)
        c = d.center(r.contiguous(),head.prior[4:].logit())
        w = head.signs*F.softplus(self.factor)
        plus = c@w.clamp_min(0.).T
        minus = c@(-w.clamp_max(0.)).T
        bridge = torch.stack((plus[:,2:],torch.zeros_like(plus[:,2:]),minus[:,2:]),-1)
        support = c@w.T
        # Keep the four-column projection and signed sum in the historical order.
        linear = combine(v+self.offset,False)+support[:,2:]
        nonlinear = combine(v+self.offset+bridge,True)
        lateral = torch.lerp(linear,nonlinear,float(progress)) if logical and progress else linear
        visual = combine(v+self.offset,logical)
        unary = torch.cat((front+support[:,:2],lateral),-1)
        terms = unary@head.states.T
        energy = terms+joint if legacy else terms+pair@head.cross.T+self.combos
        z = torch.cat((d.marginal(energy,head.states),r.detach()),1)
        return dict(z=z,energy=energy,v=v,bridge=bridge,offset=self.offset.expand_as(v),joint=joint,
                    front=front,front_bridge=support[:,:2],unary=unary,visual=visual,scores=a,nodes=nodes,
                    terms=terms,support=support,pair=pair,res=res)


def build(d,ex,ref,exchange,spec,device,fit_y):
    count = np.asarray(spec['counts'])
    freq = torch.tensor(count/count.sum(),dtype=torch.float32)
    head = d.build(ex,exchange,torch.tensor(spec['priors']),freq,ref.polarities())['open']['field']
    template = ThreePath(head,fit_y)
    nets = nn.ModuleDict({k:copy.deepcopy(template) for k in ARMS}).to(device)
    head = head.to(device)
    opt = torch.optim.AdamW([dict(params=head.parameters()),dict(params=nets.parameters())],weight_decay=.03)
    return head,nets,opt


def step(f,d,ex,head,nets,opt,raw,y,t,audit):
    lr = f.schedule(t)[0]
    for pg in opt.param_groups:
        pg['lr'] = lr
    opt.zero_grad(set_to_none=True)
    def task(q):
        return d.losses(q,y,head.prior)[0].mean()+.20*ex.ranking(q['z'],y)
    pred = head(raw)
    ref = task(pred)
    ref.backward()
    diag = dict(base=torch.cat((ref.detach().view(1),f.clip(head))))
    r = pred['z'][:,4:].detach()
    if audit:
        saved = [p.grad.clone() for p in head.parameters()]
    paths = {}
    progress = min(1.,max(0.,(t-STEPS)/STEPS))
    for key,net in nets.items():
        q = net(d,head,raw,r,key in ('logic','dc'),progress)
        if audit and t==1:
            with torch.no_grad():
                old=net(d,head,raw,r,False,0.,legacy=True)
                initial,_,nodes=head.a(raw.flatten(1,2),head.geo)
                def delta(out):
                    return [float((v-ref).abs().max()) for v,ref in
                            [(out['scores'][:,:8],initial),(out['nodes'][:,:8],nodes),
                             (out['energy'],pred['energy']),(out['z'][:,:4],pred['z'][:,:4]),(out['z'][:,4:],r)]]
                probes=dict(ten=delta(old),split=delta(q))
                res0=initial[:,4:]@head.residual.T
                support0=d.center(r.contiguous(),head.prior[4:].logit())@(head.signs*F.softplus(head.factor)).T
                u0=initial[:,:4]+res0+support0
                pair0=head.interact(nodes[:,:4].mean(1))
                original=u0@head.states.T+pair0@head.cross.T+head.combos
                strided=q['scores'][:,4:8]@head.residual.T
                terms={'res':(q['res'],res0),'strided':(strided,res0),'prior':(q['support'],support0),
                       'unary':(q['unary'],u0),'pair':(q['pair'],pair0),'base':(original,pred['energy'])}
                parts={k:float((a-b).abs().max()) for k,(a,b) in terms.items()}
                if (not torch.equal(q['z'][:,4:],r) or not torch.equal(q['nodes'][:,:8],nodes) or
                        not torch.allclose(q['z'],pred['z'],rtol=1.e-5,atol=2.e-5)):
                    raise ValueError('Initial prediction drift '+str((probes,parts)))
        main = task(q)
        aux = net.masked_loss(q['v'],y)
        if audit:
            params = [net.track.key,net.track.readout,net.track.value[1].weight]
            def probe(loss):
                g = torch.autograd.grad(loss,[q['v'],*params],retain_graph=True)
                return g[0],torch.cat([h.flatten() for h in g[1:]])
            a,b = probe(main)
            c,e = probe(aux)
            live = c!=0
            if (a.abs().sum((0,1))==0).any() or not torch.isfinite(a).all():
                raise ValueError('Detached visual factor')
            paths[key] = dict(main=a.abs().sum((0,1)).tolist(),aux=c.abs().sum((0,1)).tolist(),
                              conflict=int(((a*c<0)&live).sum()),valid=int(live.sum()),
                              shared_cos=float(F.cosine_similarity(b,e,dim=0)))
            if t==1:
                paths[key]['initial_max_abs']=probes
                paths[key]['initial_parts']=parts
        loss = main+.25*progress*aux if progress and key in ('masked','dc') else main
        loss.backward()
        grad = nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        diag[key] = torch.stack((main.detach(),aux.detach(),grad,*q['v'].detach().abs().mean((0,1))))
    if audit and not all(torch.equal(s,p.grad) for s,p in zip(saved,head.parameters())):
        raise ValueError('Unexpected gradient into paired base')
    opt.step()
    return diag,paths,[lr,.25*progress,progress]


@torch.no_grad()
def observe(f,d,head,nets,raw,group,detail):
    out = dict(base=head(raw)['z'])
    r = out['base'][:,4:]
    a,_,_ = head.a(raw.flatten(1,2),head.geo)
    out['base_visual'] = (a[:,:4]+a[:,4:]@head.residual.T)[:,2:]
    for key,net in nets.items():
        logical = key in ('logic','dc')
        q = net(d,head,raw,r,logical,1.)
        out[key] = q['z'][:,:4]
        for name in ('v','offset','bridge','front','front_bridge','joint','unary','visual','support'):
            out[key+'_'+name] = q[name]
        out[key+'_effective']=q['terms'][:,[1,2,4,8]]
        def probe(name,u):
            term=u@head.states.T
            out[key+name+'_effective']=term[:,[1,2,4,8]]
            out[key+name]=d.marginal(term+q['joint'],head.states)
        unlinked = torch.cat((q['front'],q['visual']),1)
        probe('_off',unlinked)
        for i in range(3):
            v = q['v'].clone()
            v[:,:,i] = 0.
            lat = combine(v+q['offset']+q['bridge'],True) if logical else combine(v+q['offset'],False)+q['support'][:,2:]
            u = torch.cat((q['unary'][:,:2],lat),1)
            probe('_cut'+str(i),u)
    return out


if __name__=='__main__':
    import msvcrt
    from fate_oia.engine.ci26_base import log
    parser = argparse.ArgumentParser()
    for key in ('root','source','exchange','addon','fork','driver'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--resume',action='store_true')
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location('rgb_driver',args.driver)
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    del args.driver
    args.root.mkdir(exist_ok=args.resume)
    with (args.root/'lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            driver.trainer(**vars(args),trial=sys.modules[__name__])
        except Exception as exc:
            log(args.root,'failed',error=type(exc).__name__,message=str(exc)[:500])
            raise
