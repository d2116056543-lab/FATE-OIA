"""RGB screen for conditional pre-pooling evidence. No test selection or feature archive."""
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


ARMS = ('base', 'unary', 'balanced', 'static', 'dynamic')
SEED, STEPS = 282113, 389
DESIGN = dict(epochs=4, warmup=1, ramp='epoch two', lr=.00075, wd=.03,
              anchors=6, width=96, slots=8, unary=.5, balance=.05, cap=2.5,
              reason='one shared track, action gradients blocked',
              scope='Image-conditioned soft spatial weights. No hard retrieval or stopping claim.')


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def module(path, name):
    spec = importlib.util.spec_from_file_location(name,path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def read(path):
    return json.loads(path.read_bytes())


def norm(x):
    return F.normalize(x,dim=-1)


class Original(nn.Module):
    def __init__(self, head):
        super().__init__()
        for k in ('a','residual','interact','combos','factor'):
            setattr(self,k,copy.deepcopy(getattr(head,k)))

    def forward(self, raw, geo):
        return original_forward(self,raw,geo)


class Relative(nn.Module):
    def __init__(self,head):
        super().__init__()
        self.proj = nn.Linear(1152,96,bias=False)
        self.geo = nn.Linear(6,96,bias=False)
        self.basis = nn.Parameter(torch.randn(6,96))
        self.static = nn.Parameter(torch.randn(6,96))
        self.point = nn.Linear(96,96,bias=False)
        self.delta = nn.Linear(96,96,bias=False)
        self.profile = nn.Linear(6,96,bias=False)
        self.loc = nn.Linear(6,8,bias=False)
        self.q = nn.Parameter(torch.randn(8,96)*.1)
        self.qshift = nn.Linear(96,96,bias=False)
        nn.init.zeros_(self.qshift.weight)
        self.key = nn.Linear(96,96,bias=False)
        self.phi = nn.Linear(96,8)
        self.temp = nn.Parameter(torch.full((8,),.5))
        self.empty = nn.Parameter(torch.full((8,),-1.5))
        self.bias = nn.Parameter(torch.zeros(4))
        self.pair = nn.Sequential(nn.Linear(192,32),nn.GELU(),nn.Linear(32,1))
        self.register_buffer('ij',torch.triu_indices(4,4,1))
        for k in ('factor','combos'):
            setattr(self,k,copy.deepcopy(getattr(head,k)))

    def prepare(self,x,geo):
        z = F.layer_norm(self.proj(x)+self.geo(geo),(96,))
        unit = norm(z)
        r = (5.*(unit@norm(self.basis).T)).softmax(-1)
        pooled = (r.transpose(1,2)@z)/r.sum(1).unsqueeze(2).clamp_min(1.e-6)
        source = F.layer_norm(pooled,(96,))
        center = F.layer_norm(self.static,(96,)).unsqueeze(0).expand_as(source)
        return z, unit, r, source, center, geo

    def contrast(self, parts, alpha, foreign=None, no_query=False, no_residual=False):
        z, unit, r, source, center, geo = parts
        own = source if foreign is None else foreign
        # Static never uses image summaries. Dynamic cannot change logits through
        # a context-only skip: summaries must alter point values or spatial weights.
        anchor = F.layer_norm(center+alpha*own,(96,))
        value_anchor = center if no_residual else anchor
        query_anchor = center if no_query else anchor
        sim = unit@norm(value_anchor).transpose(1,2)
        contrast = z-r@value_anchor
        e = F.gelu(F.layer_norm(self.point(z)+self.delta(contrast)+self.profile(sim),(96,)))
        mixture = (4.*(norm(self.q)@norm(query_anchor).transpose(1,2))).softmax(-1)
        query = self.q+self.qshift(mixture@query_anchor)
        scores = (norm(query)@norm(self.key(e)).transpose(1,2))*(.5+5.5*self.temp.sigmoid())[:,None]
        scores = scores + self.loc(geo).transpose(-1,-2)
        null = (self.empty+math.log(z.size(1))).view(1,8,1).expand(len(z),-1,-1)
        att = torch.cat([scores,null],2).softmax(2)
        live = att[:,:,:-1]
        pos,neg = (live*F.softplus(self.phi(e)).transpose(1,2)).sum(2).chunk(2,1)
        visual = pos-neg+self.bias
        h = (live[:,:4]-live[:,4:])@e
        a,b = self.ij
        pair = 2.*self.pair(torch.cat([h[:,a],h[:,b]],2)).squeeze(2).tanh()
        return visual,pair,att,neg


def predict(d, head, net, visual, pair, reasons, no_link=False):
    effect = d.center(reasons,head.prior[4:].logit())@(head.signs*F.softplus(net.factor)).T
    unary = visual if no_link else visual+effect
    energy = unary@head.states.T+pair@head.cross.T+net.combos
    action = d.marginal(energy,head.states)
    return dict(z=torch.cat([action,reasons],1),energy=energy,unary=unary)


def build(d,ex,ref,exchange,spec,device):
    cnt = torch.tensor(spec['counts'],dtype=torch.float64)
    freq = (cnt/cnt.sum()).float()
    base = d.build(ex,exchange,torch.tensor(spec['priors']),freq,ref.polarities())['open']['field']
    old, new = Original(base), Relative(base)
    nets = nn.ModuleDict(dict(base=base,unary=old,balanced=copy.deepcopy(old),
                              static=new,dynamic=copy.deepcopy(new))).to(device)
    weights = (freq.mean()/freq).pow(.25).clamp(1.,2.5).to(device)
    opt = torch.optim.AdamW(nets.parameters(),lr=.00075,weight_decay=.03)
    return nets, opt, weights


def schedule(t):
    r = t/(4*STEPS)
    lr = .00075*min(1.,r/.08)*(.55+.45*math.cos(math.pi*max(0.,r-.08)/.92))
    return lr, max(0.,min(1.,(t-STEPS)/STEPS))


def step(d,ex,nets,opt,weights,raw,y,t,audit):
    lr,alpha = schedule(t)
    opt.param_groups[0]['lr'] = lr
    opt.zero_grad(set_to_none=True)
    head = nets['base']
    b = head(raw)
    z = b['z'].detach()
    reasons = z[:,4:]
    main = d.losses(b,y,head.prior)[0].mean()+.20*ex.ranking(b['z'],y)
    main.backward()
    reason = [*head.r.parameters(),head.bias]
    exclude = set(map(id,reason))
    action = [p for p in head.parameters() if id(p) not in exclude]
    def clip(params):
        return nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
    report = {'base':torch.stack((main.detach(),clip(action),clip(reason)))}
    if audit:
        before = [p.grad.clone() for p in head.parameters()]
    x = raw.flatten(1,2)
    state = (y[:,:4].long()*(1<<torch.arange(4,device=y.device))).sum(1)
    ctrl = None
    for k in ARMS[1:]:
        net = nets[k]
        bal = x.new_zeros(())
        if k in ('unary','balanced'):
            vis,pair = net(x,head.geo)
        else:
            parts = net.prepare(x,head.geo)
            vis,pair,att,_ = net.contrast(parts,alpha if k=='dynamic' else 0.)
            r = parts[2]
            mean = r.mean((0,1))
            # Uniform assignments at every location are not a diverse dictionary.
            bal = (mean*mean.clamp_min(1.e-8).log()).sum()-(r*r.clamp_min(1.e-8).log()).sum(2).mean()
        out = predict(d,head,net,vis,pair,reasons)
        if audit and not alpha:
            if k=='static':
                ctrl = out['z'].detach()
            else:
                check(torch.equal(out['z'],ctrl if k=='dynamic' else z),'Warm-up predictions differ')
        # Use the original loss graph during the common epoch so old heads replay exactly.
        if not alpha:
            loss = d.losses(out,y,head.prior)[0].mean()
        else:
            scale = weights[state] if k!='unary' else torch.ones_like(y[:,0])
            scale = 1.+alpha*(scale-1.)
            ce = F.cross_entropy(out['energy'],state,reduction='none')
            loss = (ce*scale).sum()/scale.sum()
        extra = F.binary_cross_entropy_with_logits(out['unary'],y[:,:4])
        loss = loss+.20*ex.ranking(out['z'],y)+alpha*(.5*extra+.05*bal)
        probe = x.new_zeros(2)
        if audit and k in ('static','dynamic'):
            # Test the task gradient, not the diversity regularizer.
            gu,gq = torch.autograd.grad(F.cross_entropy(out['energy'],state),
                        (parts[3],net.qshift.weight),retain_graph=True)
            probe = torch.stack([gu.norm(),gq.norm()])
            check((bool(probe[0]>0)==bool(k=='dynamic' and alpha)) and probe[1]>0,'Inactive anchor path')
        loss.backward()
        report[k] = torch.cat((torch.stack([loss.detach(),extra.detach(),bal.detach(),clip(net.parameters())]),probe))
        if k in ('static','dynamic'):
            del parts,r,att
    if audit:
        check(all(torch.equal(old,p.grad) for old,p in zip(before,head.parameters())), 'Action modified common head')
        check(all(torch.isfinite(v).all() for v in report.values()),'Nonfinite loss')
    opt.step()
    return report


@torch.no_grad()
def observe(d,ref,nets,raw,g,tag,center,t):
    head = nets['base']
    x = raw.flatten(1,2)
    b = head(raw)['z']
    r = b[:,4:]
    out = dict(base=b)
    for k in ARMS[1:]:
        net=nets[k]
        if k in ('unary','balanced'):
            vis,pair=net(x,head.geo)
        else:
            parts=net.prepare(x,head.geo)
            vis,pair,att,neg=net.contrast(parts,float(k=='dynamic'))
        pred=predict(d,head,net,vis,pair,r)
        out[k]=pred['z'][:,:4]
        if tag=='outer':
            out[k+'_solo']=pred['unary']
    if tag=='outer':
        # Recompute every affected path instead of swapping the final scores.
        j=ref.nearest(b[:,:4].sigmoid(),g)
        out['donor_group']=g[j]
        out['null']=att[:,:,-1]
        out['ambiguity']=-(parts[2]*parts[2].clamp_min(1.e-8).log()).sum(2).mean(1)
        out['basis_mass']=parts[2].mean(1)
        out['signed_abs']=torch.cat([vis-net.bias+neg,neg],1)
        out['no_link']=predict(d,head,net,vis,pair,r,True)['z'][:,:4]
        out['no_veto']=predict(d,head,net,vis+neg,pair,r)['z'][:,:4]
        va,pa=original_forward(head,x,head.geo)
        out['base_solo']=predict(d,head,head,va,pa,r)['unary']
        rng=torch.Generator(device=x.device).manual_seed(48483+t)
        geo=head.geo[torch.randperm(x.shape[1],device=x.device,generator=rng)]
        va,pa=original_forward(head,x,geo)
        out['base_geo']=predict(d,head,head,va,pa,r)['z'][:,:4]
        for name,opt in [('donor',dict(foreign=parts[3][j])),('mean',dict(foreign=center)),
                         ('no_query',dict(no_query=True)),('no_delta',dict(no_residual=True)),
                         ('off',{}),('scramble',{})]:
            feed=parts if name!='scramble' else net.prepare(x,geo)
            v,p,a,_=net.contrast(feed,float(name!='off'),**opt)
            out[name]=predict(d,head,net,v,p,r)['z'][:,:4]
            out[name+'_tv']=.5*(att-a).abs().sum(2)
    return out,parts[3].sum(0,dtype=torch.float64)


def original_forward(head,x,geo):
    a,_,h=head.a(x,geo)
    return a[:,:4]+a[:,4:]@head.residual.T,head.interact(h[:,:4].mean(1))


@torch.no_grad()
def evaluate(root, tag, encode, nets, d, ref, loader, ds, ids, groups, center, reference, prior_key):
    from fate_oia.engine.ci26_base import truth,log
    from fate_oia.engine.ci27_replay import atomic_npz
    from fate_oia.engine.train_ci26 import check_batch_names
    nets.eval()
    names=[ds.samples[i].file_name for i in ids]
    values, pos, total = {}, 0, 0.
    for batch in loader.order(ids):
        n=check_batch_names([batch],names,pos)
        group=torch.as_tensor(groups[ids[pos:pos+n]],device='cuda')
        out,mass=observe(d,ref,nets,encode(batch),group,tag,center,pos)
        total=total+mass
        out['y']=truth(batch).bool()
        for k,v in out.items():
            values.setdefault(k,[]).append(v.cpu().numpy())
        pos+=n
        if pos%900==0 or pos==len(ids):
            log(root,'eval',tag=tag,n=pos)
    arr={k:np.concatenate(v) for k,v in values.items()}
    check(pos==len(ids) and all(np.isfinite(v).all() for v in arr.values()),'Incomplete rows')
    if tag!='seen':
        with np.load(reference/(tag+'.npz'),allow_pickle=False) as f:
            check(np.array_equal(f['names'],names) and np.array_equal(f['y'],arr['y']),'Different control rows')
            old=f[prior_key]
            log(root,'replay',tag=tag,exact=bool(np.array_equal(arr['base'],old)),
                max_error=float(np.abs(arr['base']-old).max()))
    digest=atomic_npz(root/(tag+'.npz'),idx=np.array(ids),names=np.array(names),group=groups[ids],**arr)
    return digest,(total/pos).float().unsqueeze(0)


def trainer(root,source,exchange,addon,resume,trunk,depth):
    from fate_oia.engine.ci26_base import (OrderedImages,atomic,digest_state,file_sha256,load,log,
                                         make_base,object_sha256,seed_all,truth)
    from fate_oia.engine.ci27_data import data,load_plan,split_indices
    from fate_oia.engine.train_ci26 import source_id,shuffled,check_batch_names,verify_space
    parent=Path('../ci28_demand02')
    m,end=[read(parent/k) for k in ('manifest.json','COMPLETE.json')]
    spec=read(Path('../ci28_exchange01/manifest.json'))
    scan=Path('../ci27_scan01/data.json')
    check(m['identity']==end['identity'] and spec['identity']==m['parent'] and not end['test'] and
          m['seed']==SEED and m['source']==source_id() and m['scan']==file_sha256(scan) and
          m['ref']==file_sha256(source) and m['exchange']==file_sha256(exchange) and
          m['addon']==file_sha256(addon),'Source mismatch')
    ex,d=module(exchange,'exchange'),module(addon,'demand')
    ref=ex.load_source(source)
    cfg,opt,ds,_=data()
    g,split=load_plan(scan,ds)
    groups=np.unique(g,return_inverse=True)[1].reshape(-1)
    fit,cal,outer=split_indices(g,split,4)
    fit=sorted(set(fit)-set(cal))
    outer=shuffled(outer,23275)
    check([len(fit),len(cal),len(outer)]==[11646,1312,3124] and
          [object_sha256(x) for x in (fit,cal,outer)]==m['split'],'Split mismatch')
    seed_all(SEED)
    if depth=='open_g':
        check(trunk is None,'Unexpected trunk')
        backbone=make_base(cfg,opt).foundation.dino.eval().requires_grad_(False)
        def encode(b):
            return ref.encode(backbone,b).float()
        reference=parent
    else:
        reference=Path('../ci28_trunk01')
        tm=read(reference/'manifest.json')
        check(file_sha256(trunk)==tm['script'] and tm['parent']==m['identity'],'Unknown trunk script')
        reg=module(trunk,'reg')
        backbone=reg.RegSmall(Path('../dinov2_vits14_reg4_pretrain.pth')).cuda()
        def encode(b):
            return backbone(b['image'].cuda(non_blocking=True),ref)[depth]
    prev=read(reference/'COMPLETE.json')
    public=digest_state(backbone.state_dict())
    count=m['held'] if depth=='open_g' else prev['n']
    check(public==prev['backbone'] and not prev['test'] and count==3124 and prev['steps']==1556 and
          all(file_sha256(reference/(k+'.npz'))==v for k,v in prev['files'].items()),'Control changed')
    seed_all(SEED)
    nets,optimizer,weights=build(d,ex,ref,exchange,spec,'cuda')
    def hashes():
        return {k:digest_state(v.state_dict()) for k,v in nets.items()}
    init=hashes()
    check(init['unary']==init['balanced'] and init['static']==init['dynamic'],'Unpaired initialization')
    info=dict(script=file_sha256(Path(__file__)),source=m['source'],ref=m['ref'],exchange=m['exchange'],
        addon=m['addon'],parent=m['identity'],scan=m['scan'],split=m['split'],backbone=public,
        depth=depth,reference=prev['identity'],trunk=file_sha256(trunk) if trunk else None,
        test=False,feature_cache=False,batch=30,seed=SEED,steps=STEPS,epochs=4,fit=len(fit),cal=len(cal),
        outer=len(outer),arms=list(ARMS),initial=init,params={k:sum(p.numel() for p in h.parameters())
        for k,h in nets.items()},design=DESIGN,selection='final only; no test',class_weights=weights.tolist())
    identity=object_sha256(info)
    manifest=dict(identity=identity,**info)
    path=root/'last.pth'
    verify_space(root,opt)
    start=0
    if resume:
        check(read(root/'manifest.json')==manifest and not (root/'COMPLETE.json').exists(),'Resume identity')
        if path.exists():
            ck=load(path)
            check(ck['identity']==identity and 0<ck['step']<=4*STEPS,'Resume protocol')
            nets.load_state_dict(ck['model'])
            optimizer.load_state_dict(ck['opt'])
            start=ck['step']
            del ck
            log(root,'resume',step=start)
    else:
        atomic(root/'manifest.json',manifest)
        log(root,'init',identity=identity,params=info['params'],public=public)
    loader=OrderedImages(ds,cfg,30,4,SEED)
    for ep in range(start//STEPS,4):
        order=shuffled(fit,SEED+ep+1)
        names=[ds.samples[i].file_name for i in order]
        pos=max(0,(start-ep*STEPS)*30)
        nets.train()
        for j,batch in enumerate(loader.order(order[pos:]),pos//30):
            n=check_batch_names([batch],names,pos)
            t=ep*STEPS+j+1
            diag=step(d,ex,nets,optimizer,weights,encode(batch),truth(batch).cuda(),t,j==0)
            pos+=n
            if j%60==0 or pos==len(order):
                log(root,'update',step=t,n=pos,epoch=ep+1,schedule=schedule(t),
                    diag={k:v.tolist() for k,v in diag.items()},peak_mib=torch.cuda.max_memory_reserved()//2**20)
            if pos==len(fit):
                w=hashes()
                check((w['unary']==w['balanced'])==(ep==0) and
                      (w['dynamic']==w['static'])==(ep==0),'Arm coupling or missing update')
                log(root,'coverage',step=t,n=pos,epoch=ep+1,order=object_sha256(order),heads=w)
            if t in (1,STEPS+1) or j%100==99 or pos==len(fit):
                verify_space(root,opt)
                atomic(path,dict(identity=identity,step=t,model=nets.state_dict(),opt=optimizer.state_dict()))
        check(pos==len(fit),'Coverage')
    final=digest_state(nets.state_dict())
    ck=load(path)
    check(ck['identity']==identity and ck['step']==4*STEPS and digest_state(ck['model'])==final,'Final checkpoint')
    nets.load_state_dict(ck['model'])
    del ck
    files={}
    center=None
    for tag,ids in [('cal',cal),('seen',shuffled(fit,SEED+101)[:len(cal)]),('outer',outer)]:
        files[tag],mean=evaluate(root,tag,encode,nets,d,ref,loader,ds,ids,groups,center,reference,depth)
        if tag=='cal':
            center=mean
    check(digest_state(nets.state_dict())==final and digest_state(backbone.state_dict())==public,'Weights changed')
    atomic(root/'COMPLETE.json',dict(identity=identity,test=False,steps=4*STEPS,n=len(outer),backbone=public,
        weights=final,checkpoint=file_sha256(path),files=files))
    log(root,'complete',steps=4*STEPS,n=len(outer),weights=final)


if __name__=='__main__':
    import msvcrt
    parser=argparse.ArgumentParser()
    for arg in ('root','source','exchange','addon'):
        parser.add_argument('--'+arg,type=Path,required=True)
    parser.add_argument('--trunk',type=Path)
    parser.add_argument('--depth',choices=('open_g','reg11','reg12'),default='open_g')
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    args.root.mkdir(exist_ok=args.resume)
    with (args.root/'lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            trainer(**vars(args))
        except Exception as exc:
            from fate_oia.engine.ci26_base import log
            log(args.root,'failed',error=type(exc).__name__,message=str(exc)[:550])
            raise
