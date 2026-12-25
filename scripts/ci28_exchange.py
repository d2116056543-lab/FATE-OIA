"""Single-frame evidence exchange: full-field predictor and detached equal-budget read supervision."""
import argparse
import copy
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def load_source(path):
    spec = importlib.util.spec_from_file_location('fcrd_reference', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fine_geometry():
    # Cell-major order, then local (5,5), matching the verified DINO layout in reducer().
    c = torch.arange(144)[:, None]
    t = torch.arange(25)[None, :]
    x = (5*(c % 16) + t % 5) / 39.5 - 1.
    y = (5*(c // 16) + t // 5) / 22. - 1.
    return torch.stack((x, y, x.abs(), x*y, x*x, y*y), -1).flatten(0, 1)


def act_logits(energy, states):
    z = energy.float().unsqueeze(-1)
    return (torch.logsumexp(z.masked_fill(states==0, -torch.inf), -2) -
            torch.logsumexp(z.masked_fill(states==1, -torch.inf), -2))


def centered(z, prior):
    return torch.tanh(.5*(z-prior[4:].logit()))


class Field(nn.Module):
    def __init__(self, prior, freq, signs):
        super().__init__()
        self.register_buffer('prior', prior)
        self.register_buffer('signs', signs)
        states = ((torch.arange(16)[:, None] >> torch.arange(4)) & 1).float()
        self.register_buffer('states', states)
        i, j = torch.triu_indices(4, 4, 1)
        self.register_buffer('cross', states[:, i]*states[:, j])
        self.register_buffer('geo', fine_geometry())
        self.key = nn.Parameter(torch.randn(3, 64, 384) / math.sqrt(384))
        self.query = nn.Parameter(torch.randn(3, 29, 64))
        self.layers = nn.Parameter(torch.zeros(29, 3))
        self.loc = nn.Linear(6, 29, bias=False)
        self.value = nn.Sequential(nn.LayerNorm(1152), nn.Linear(1152, 192), nn.GELU(), nn.LayerNorm(192))
        self.readout = nn.Parameter(torch.randn(29, 192)*.045)
        self.bias = nn.Parameter(prior[4:].logit())
        self.combos = nn.Parameter(freq.log())
        self.residual = nn.Parameter(torch.eye(4)*.25)
        self.factor = nn.Parameter(torch.full((4,21), -1.5))
        self.interact = nn.Linear(192, 6)

    def forward(self, raw):
        # Fold the linear query/key products before reading all 3,600 patches.
        w = (self.query @ self.key).transpose(0,1) * self.layers.softmax(-1)[:, :, None]
        fine = raw.flatten(1,2)
        s = F.linear(fine, w.flatten(1)/8.) + self.loc(self.geo)
        a = (s.transpose(1,2)/2.5).softmax(2)
        nodes = self.value(a @ fine)
        v = (nodes*self.readout).sum(2)
        r = self.bias + v[:, 4:25]
        vis = v[:, :4] + v[:, 25:] @ self.residual.T
        support = centered(r,self.prior) @ (self.signs*F.softplus(self.factor)).T
        pair = self.interact(nodes[:, :4].mean(1))
        energy = (vis+support) @ self.states.T + pair @ self.cross.T + self.combos
        att = a.reshape(len(raw),29,144,25).sum(-1)
        return dict(z=torch.cat((act_logits(energy,self.states),r),-1), energy=energy, att=att)


def pick(x, ids):
    return x[torch.arange(len(x),device=x.device)[:,None],ids]


def merge(*cells):
    return tuple(torch.cat(parts,1) for parts in zip(*cells))


class Exchange(nn.Module):
    def __init__(self, global_net):
        super().__init__()
        for k in ('prior','signs','states'):
            self.register_buffer(k,getattr(global_net,k).clone())
        self.register_buffer('geo',fine_geometry().view(144,25,6).mean(1))
        self.context = nn.Sequential(nn.LayerNorm(1152),nn.Linear(1152,48,bias=False))
        self.geom = nn.Linear(6,48,bias=False)
        self.route = nn.Linear(25,48)
        self.post = nn.Sequential(nn.Linear(25+29+96,24,bias=False),nn.Tanh(),nn.Linear(24,48,bias=False))
        self.proj = nn.Linear(1152,160,bias=False)
        self.query = nn.Parameter(torch.randn(29,64))
        self.empty = nn.Parameter(torch.full((29,),math.log(400.)))
        self.decode = nn.Linear(96,80,bias=False)
        self.weight = nn.Parameter(torch.randn(29,80)*.10)
        self.residual = nn.Parameter(torch.eye(4)*.25)
        self.factor = nn.Parameter(torch.full((4,21),-1.5))

    def content(self, v):
        k, val = self.proj(v).split((64,96),-1)
        val = val-val[:,:,:1]
        val = val-val.mean(2,keepdim=True)
        # No routing score in the read. The exponential is bounded only for numerical safety.
        mass = (F.linear(k,self.query)/8.).transpose(2,3).clamp(-16.,16.).exp()
        return mass @ val, mass.sum(-1)

    def combine(self, parts):
        n, z = parts
        den = z.sum(1) + self.empty.exp()
        return n.sum(1)/den.unsqueeze(-1), self.empty.exp()/den, z/den[:,None]

    def update(self, x, e, mode='both'):
        scores = (self.decode(e).tanh()*self.weight).sum(-1)
        r = x['z'][:,4:]
        energy = x['energy']
        if scores.ndim==3:
            r, energy = r[:,None], energy[:,None]
        dr = scores[...,4:25]
        direct = scores[...,:4]+scores[...,25:] @ self.residual.T
        factor = (centered(r+dr,self.prior)-centered(r,self.prior)) @ (self.signs*F.softplus(self.factor)).T
        du = (0 if mode=='indirect' else direct)+(0 if mode=='direct' else factor)
        joint = energy + du @ self.states.T
        return dict(z=torch.cat((act_logits(joint,self.states),r+dr),-1),energy=joint,direct=direct,factor=factor)

    def response(self, x, first):
        e, null, _ = self.combine(first)
        pred = self.update(x,e)
        state = torch.cat((pred['z']-x['z'],null,e.mean(1)),-1).detach()
        return pred, state

    def choose(self, x, means, first_ids, state, scale):
        code = self.context(means) + self.geom(self.geo)
        query = self.route(x['z'].tanh()) + scale*self.post(state)
        logits = (code * query[:,None]).sum(-1)/math.sqrt(48.)
        return logits.masked_fill(torch.zeros_like(logits,dtype=torch.bool).scatter_(1,first_ids,True),-torch.inf)

    @torch.no_grad()
    def exchange_values(self, x, parts, probes, y, out):
        # Evaluate eight simultaneous-in-batch, one-for-one substitutions. Each sees 16 cells.
        n,z = parts
        other_n,other_z = probes
        num = n.sum(1,keepdim=True) - n[:,8:] + other_n
        den = z.sum(1,keepdim=True) - z[:,8:] + other_z + self.empty.exp()
        e = num/den.unsqueeze(-1)
        new = self.update(x,e)
        gain = risk(new,y,self.prior) - risk(out,y,self.prior)[:,None]
        return gain, new


def risk(out, y, prior):
    k = (y[:,:4].long() * (1 << torch.arange(4,device=y.device))).sum(-1)
    r = out['z'][...,4:]
    t = y[:,4:]
    if r.ndim==3:
        k = k[:,None].expand(-1,r.size(1))
        t = t[:,None].expand_as(r)
    ce = -out['energy'].log_softmax(-1).gather(-1,k[...,None]).squeeze(-1)
    w = ((1.-prior[4:])/prior[4:]).sqrt().clamp(1.,5.)
    return ce+F.binary_cross_entropy_with_logits(r+w.log(),t,pos_weight=w,reduction='none').mean(-1)


def ranking(z,y,focus=None,helpful=None):
    weight = ((y[:,None]>0)&(y[None,:]==0)).float()
    delta = z[:,None]-z[None,:]
    if focus is not None:
        gap = focus[:,None]-focus[None,:]
        weight = weight*(-2*gap.abs()).exp()*(1.+(gap<=0).float())
    if helpful is not None:
        d = helpful[:,None]-helpful[None,:]
        # Negative evidence from a mistaken local ordering must never upweight the global pair.
        weight = weight*(1.+1.5*(4*d).sigmoid()*((d>0)&(delta.detach()<=.5)))
    loss = (weight*F.softplus(-delta)).sum((0,1))/weight.sum((0,1)).clamp_min(1.e-6)
    return .5*(loss[:4].mean()+loss[4:].mean())


def plan(net, raw, means, scale):
    global_out = net['field'](raw)
    x = {k:v.detach() for k,v in global_out.items()}
    a = net['reader']
    first = x['att'].mean(1).topk(8,1).indices
    anchor = a.content(pick(raw,first))
    pred, signal = a.response(x,anchor)
    scores = a.choose(x,means,first,signal,scale)
    second = scores.topk(8,1).indices
    parts = merge(anchor,a.content(pick(raw,second)))
    e, null, footprint = a.combine(parts)
    final = a.update(x,e)
    return global_out, x, first, second, pred, signal, scores, parts, final, null, footprint


def train_arm(net,raw,means,y,donor,noise,scale,mutual,check):
    g,x,first,second,pred,signal,s,parts,final,null,mass = plan(net,raw,means,scale)
    a=net['reader']
    selected=torch.cat((first,second),1)
    hidden=s.detach().scatter(1,second,-torch.inf)
    probe=(hidden*.5+noise).topk(8,1).indices
    with torch.no_grad():
        probes=a.content(pick(raw,probe))
        gain,_=a.exchange_values(x,parts,probes,y,final)
    gap=s.gather(1,second)-s.gather(1,probe)
    weight=gain.abs()
    route=(weight*F.softplus(-gain.sign()*gap)).sum()/weight.sum().clamp_min(1.e-6)
    delta=final['z']-x['z']
    foreign=a.content(raw[donor[:,None],selected])
    wrong=a.update(x,a.combine(foreign)[0])['z']-x['z']
    reject=F.relu(wrong.abs()-.15*delta.detach().abs()).square().mean()+.04*wrong.square().mean()
    local=risk(final,y,a.prior).mean()+.25*ranking(final['z'],y,focus=x['z'])+.2*risk(pred,y,a.prior).mean()+.10*reject
    main=risk(g,y,a.prior).mean()+.15*ranking(g['z'],y,helpful=delta.detach() if mutual else None)
    gate=((y>0)&(x['z']<0)&(delta.detach()>.1))
    if mutual:
        target=mass.detach().transpose(1,2)[:,:25]
        target=target/target.sum(2,keepdim=True).clamp_min(1.e-9)
        original=g['att'][:,:25].gather(2,selected[:,None].expand(-1,25,-1))
        align=-(target*original.clamp_min(1.e-9).log()).sum(2)
        main=main+.05*(gate*align).sum()/gate.sum().clamp_min(1)
    if check:
        require(not (selected[:,:,None]==probe[:,None,:]).any(),'Probe collision')
        require(torch.autograd.grad(local,s,retain_graph=True,allow_unused=True)[0] is None,'Selector shortcut')
        require(all(t is None for t in torch.autograd.grad(local+route,list(net['field'].parameters()),
                retain_graph=True,allow_unused=True)), 'Nonlocal gradient')
        border=torch.autograd.grad(route,s,retain_graph=True)[0].gather(1,probe)
        require(border.abs().sum()>0 and (border*gain>=0).all(), 'Wrong probe gradient direction')
    return main+local+.25*route, torch.stack((main.detach(),local.detach(),route.detach(),
            (gain>0).float().sum(),(gain<0).float().sum(),weight.sum(),gate.float().sum(),null.detach().mean()))


@torch.no_grad()
def audit(net, raw, means, group, ref, scale, full):
    g,x,first,second,pred,signal,s,parts,final,null,mass=plan(net,raw,means,scale)
    a=net['reader']
    result=dict(global_z=g['z'],z=final['z'],first_z=pred['z'],anchors=first,chosen=second)
    if not full:
        return result
    donor=ref.nearest(x['z'].sigmoid(),group)
    anchor=tuple(v[:,:8] for v in parts)
    rest=tuple(v[:,8:] for v in parts)
    wrong_first=a.content(raw[donor[:,None],first])
    wrong_second=a.content(raw[donor[:,None],second])
    _,wrong_signal=a.response(x,wrong_first)
    wrong_addr=a.choose(x,means,first,wrong_signal,scale).topk(8,1).indices
    blank_addr=a.choose(x,means,first,signal,0.).topk(8,1).indices
    shifted=a.content(pick(raw,wrong_addr))
    blank=a.content(pick(raw,blank_addr))
    def read(left,right):
        return a.update(x,a.combine(merge(left,right))[0])['z']
    e=a.combine(parts)[0]
    flat=pick(raw,torch.cat((first,second),1)).mean(2,keepdim=True).expand(-1,-1,25,-1)
    require(torch.equal(a.update(x,a.combine(a.content(flat))[0])['z'],x['z']),'Flat changed the base')
    result.update(wrong_route=read(anchor,shifted),wrong_addr=wrong_addr,blank_addr=blank_addr,
        no_feedback=read(anchor,blank),wrong_first_fixed=read(wrong_first,rest),wrong_first_free=read(wrong_first,shifted),
        donor=read(wrong_first,wrong_second),wrong_second=read(anchor,wrong_second),null=null,source=group[donor],
        no_direct=a.update(x,e,'indirect')['z'],no_factor=a.update(x,e,'direct')['z'],
        direct=final['direct'],factor=final['factor'])
    return result


def branches(prior,freq,signs):
    field=Field(prior,freq,signs)
    net=nn.ModuleDict(dict(field=field,reader=Exchange(field)))
    return nn.ModuleDict({k:copy.deepcopy(net) for k in ('one','mutual','dynamic')})


@torch.no_grad()
def predict(model, images, ds, ids, group, dino, ref, root, tag):
    from fate_oia.engine.ci26_base import log,truth
    from fate_oia.engine.ci27_replay import atomic_npz
    from fate_oia.engine.train_ci26 import check_batch_names
    model.eval()
    names=[ds.samples[i].file_name for i in ids]
    rows={}
    pos=0
    for batch in images.order(ids):
        n=check_batch_names([batch],names,pos)
        g=torch.as_tensor(group[ids[pos:pos+n]],device='cuda')
        raw=ref.encode(dino,batch).float()
        means=raw.mean(2)
        result={}
        for k,net in model.items():
            dyn=k=='dynamic'
            pred=audit(net,raw,means,g,ref,float(dyn),dyn and tag=='outer')
            result[k]=pred.pop('z')
            result[k+'_global']=pred.pop('global_z')
            if tag=='outer':
                if dyn:
                    result.update(pred)
                else:
                    result[k+'_addresses']=torch.cat((pred['anchors'],pred['chosen']),1)
            if pos==0:
                repeat=audit(net,raw,means,g,ref,float(dyn),False)
                require(torch.equal(repeat['z'],result[k]),'Nondeterministic')
        result.update(group=g,y=truth(batch).bool())
        for k,v in result.items():
            rows.setdefault(k,[]).append(v.cpu().numpy())
        pos+=n
        if pos%900==0 or pos==len(ids):
            log(root,'evaluation',tag=tag,n=pos)
    values={k:np.concatenate(v) for k,v in rows.items()}
    require(pos==len(ids) and all(np.isfinite(v).all() for v in values.values()),'Invalid evaluation')
    return atomic_npz(root/(tag+'.npz'),names=np.array(names),idx=np.array(ids),**values)


def run(root,source,resume,smoke):
    from fate_oia.engine.ci26_base import (OrderedImages,atomic,digest_state,file_sha256,load,log,make_base,
        object_sha256,seed_all,truth)
    from fate_oia.engine.ci27_data import data,load_plan,split_indices
    from fate_oia.engine.train_ci26 import source_id,shuffled,check_batch_names,verify_space
    parent=Path('../ci28_fcrd01')
    prev=json.loads((parent/'manifest.json').read_bytes())
    done=json.loads((parent/'COMPLETE.json').read_bytes())
    scan=Path('../ci27_scan01/data.json')
    require(file_sha256(source)==prev['script'] and prev['identity']==done['identity'] and
            prev['source']==source_id() and file_sha256(scan)==prev['scan'] and not done['test'], 'Unverified inputs')
    ref=load_source(source)
    cfg,opt,ds,_=data()
    g,split=load_plan(scan,ds)
    group=np.unique(g,return_inverse=True)[1].reshape(-1)
    fit,cal,outer=split_indices(g,split,4)
    fit=sorted(set(fit)-set(cal))
    outer=shuffled(outer,23275)
    require([object_sha256(t) for t in (fit,cal,outer)]==prev['split'] and
        len(set(g))==sum(len(set(group[k])) for k in (fit,cal,outer)), 'Unsafe split')
    labels=np.asarray([ds.samples[j].action+ds.samples[j].reason for j in fit],dtype=np.float32)
    prior=(labels.sum(0)+1)/(len(labels)+2)
    counts=np.bincount((labels[:,:4]@2**np.arange(4)).astype(int),minlength=16)+1
    require(prior.tolist()==prev['priors'] and counts.tolist()==prev['counts'],'Priors')
    if smoke:
        fit,cal,outer=fit[:60],cal[:30],outer[:30]
    seed,batch=prev['seed'],prev['batch']
    feedback=[0.,1.] if smoke else [0.,1/3,2/3,1.]
    steps=math.ceil(len(fit)/batch)
    epochs=len(feedback)
    info=dict(script=file_sha256(Path(__file__)),source=prev['source'],scan=prev['scan'],ref=prev['script'],
        parent=prev['identity'],test=False,feature_cache=False,smoke=smoke,seed=seed,epochs=epochs,batch=batch,
        steps=steps,fit=len(fit),cal=len(cal),held=len(outer),feedback=feedback,lr=.00075,warm=.08,wd=.03,
        split=[object_sha256(v) for v in (fit,cal,outer)],budget=[8,8],probe=8,views=1,priors=prior.tolist(),
        counts=counts.tolist(),calibration='one global shared; solo cuts descriptive',selection='last epoch only',
        arms=['one','mutual','dynamic'],route='exact matched swap on joint CE plus shifted reason BCE',
        controls='same seed, reads, probes, image order, no gradients across branches')
    key=object_sha256(info)
    if resume:
        require(json.loads((root/'manifest.json').read_bytes())['identity']==key and not (root/'COMPLETE.json').exists(),'Resume')
    else:
        atomic(root/'manifest.json',dict(identity=key,**info))
    verify_space(root,opt)
    seed_all(seed)
    dino=make_base(cfg,opt).foundation.dino.eval().requires_grad_(False)
    before=digest_state(dino.state_dict())
    require(before==done['backbone'],'Trunk drift')
    seed_all(seed)
    model=branches(torch.tensor(prior),torch.tensor(counts/counts.sum(),dtype=torch.float32),ref.polarities()).cuda()
    init=[digest_state(v.state_dict()) for v in model.values()]
    require(len(set(init))==1,'Different initial weights')
    log(root,'init',identity=key,backbone=before,weights=init,params=sum(t.numel() for t in model['one'].parameters()))
    optm=torch.optim.AdamW(model.parameters(),lr=info['lr'],weight_decay=info['wd'])
    path=root/'last.pth'
    start=0
    if resume:
        ck=load(path)
        require(ck['identity']==key and ck['backbone']==before, 'Changed checkpoint')
        model.load_state_dict(ck['model'])
        optm.load_state_dict(ck['optimizer'])
        start=ck['step']
        log(root,'resumed',step=start)
    images=OrderedImages(ds,cfg,batch,4,seed)
    total=epochs*steps
    for ep in range(start//steps,epochs):
        model.train()
        order=shuffled(fit,seed+ep+1)
        names=[ds.samples[i].file_name for i in order]
        pos=max(0,(start-ep*steps)*batch)
        for j,b in enumerate(images.order(order[pos:]),pos//batch):
            t=ep*steps+j+1
            n=check_batch_names([b],names,pos)
            group_id=torch.as_tensor(group[order[pos:pos+n]],device='cuda')
            y=truth(b).cuda()
            raw=ref.encode(dino,b).float()
            means=raw.mean(2)
            rng=torch.Generator(device='cuda').manual_seed(seed+99000+t)
            noise=-torch.empty(n,144,device='cuda').exponential_(generator=rng).log()
            r=t/total
            c=max(0.,r-info['warm'])/(1.-info['warm'])
            lr=info['lr']*min(1.,r/info['warm'])*(.55+.45*math.cos(math.pi*c))
            optm.param_groups[0]['lr']=lr
            optm.zero_grad(set_to_none=True)
            diag=[]
            with torch.no_grad():
                donor=ref.nearest(model['one']['field'](raw)['z'].sigmoid(),group_id)
            for k,net in model.items():
                scale=feedback[ep] if k=='dynamic' else 0.
                loss,stat=train_arm(net,raw,means,y,donor,noise,scale,ep>0 and k!='one',j==0)
                loss.backward()
                norms=[torch.nn.utils.clip_grad_norm_(part.parameters(),1.,error_if_nonfinite=True) for part in net.values()]
                diag.append(torch.cat((stat,torch.stack(norms))))
            if j==0:
                probes=[float(net['reader'].post[0].weight.grad.norm()) for net in model.values()]
                require(probes[:2]==[0.,0.] and (probes[-1]>0)==(ep>0),'Feedback gradient')
                log(root,'path',epoch=ep+1,scale=feedback[ep],post_grad=probes,no_shortcut=True,probe_gradient=True)
            optm.step()
            pos+=n
            if j%60==0 or pos==len(order):
                log(root,'update',step=t,epoch=ep+1,n=pos,lr=lr,diag=torch.stack(diag).tolist(),
                    peak_mib=torch.cuda.max_memory_reserved()//2**20)
            if t==1 or t%100==0 or pos==len(order):
                verify_space(root,opt)
                atomic(path,dict(identity=key,step=t,backbone=before,model=model.state_dict(),optimizer=optm.state_dict()))
        require(pos==len(order),'Incomplete epoch')
        hashes=[digest_state(net.state_dict()) for net in model.values()]
        require(len(set(hashes))==(1 if ep==0 else 3),'Unexpected arms')
        log(root,'coverage',n=pos,epoch=ep+1,order=object_sha256(order),weights=hashes)
    ck=load(path)
    final=digest_state(model.state_dict())
    require(ck['step']==total and ck['identity']==key and digest_state(ck['model'])==final,'Bad final state')
    model.load_state_dict(ck['model'])
    files={tag:predict(model,images,ds,ids,group,dino,ref,root,tag) for tag,ids in [('cal',cal),('outer',outer)]}
    require(digest_state(model.state_dict())==final and digest_state(dino.state_dict())==before,'State changed')
    atomic(root/'COMPLETE.json',dict(identity=key,files=files,test=False,smoke=smoke,steps=total,
        checkpoint=file_sha256(path),weights=final,backbone=before))
    log(root,'complete',n=len(outer),steps=total,weights=final)


if __name__=='__main__':
    import msvcrt
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    args.root.mkdir(exist_ok=args.resume)
    with (args.root/'lock').open('a+b') as fp:
        fp.seek(0)
        msvcrt.locking(fp.fileno(),msvcrt.LK_NBLCK,1)
        run(**vars(args))
