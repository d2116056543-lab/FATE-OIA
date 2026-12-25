"""Matched single-frame screens for dual-hypothesis, pre-pooling visual queries."""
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


SEED, STEPS, WIDTH = 282113, 389, 96
ARMS = ('static', 'parallel', 'feedback', 'without_reason', 'residual', 'complement')
DESIGN = dict(epochs=4, warmup=1, ramp='second epoch', lr=.00075, wd=.03, slots=8, reads=2,
              width=WIDTH, levels=[3,7,11], comp=.05, rank=.20, positions=3600, reason_dim=192,
              control='one shared frozen encoder, identical reason outputs, no test',
              selection='fixed epoch 4, no sweeps', projection='remove first and reason directions')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def module(path, tag):
    spec = importlib.util.spec_from_file_location(tag, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def read(path):
    return json.loads(path.read_bytes())


def unit(x):
    scale = x.norm(dim=-1, keepdim=True)
    return torch.where(scale > 1.e-4, x / scale.clamp_min(1.e-4), torch.zeros_like(x))


def remove_basis(x, first, reason):
    a = unit(first.detach())
    r = reason.detach()
    # A second pass prevents near-collinear conditioning from amplifying roundoff.
    for _ in range(2):
        r = r - (a*r).sum(-1,keepdim=True)*a
    b = unit(r)
    return x - (a*x).sum(-1,keepdim=True)*a - (b*x).sum(-1,keepdim=True)*b


def overlap(weights, layers):
    # Conditional spatial mass excludes abstention; equal uniform layers have overlap one.
    left, right = weights.chunk(2,1)
    space = (left*right).clamp_min(1.e-24).sqrt().sum(-1)
    l, r = layers.chunk(2,1)
    return space*F.cosine_similarity(l,r,dim=-1)


def normalize(raw):
    x = raw.reshape(len(raw),-1,3,384)
    return F.layer_norm(x,(384,)).flatten(2)


def by_layer(x, w, mix, value):
    # Mix only after spatial pooling: no [B,8,3600,96] per-slot value tensor.
    pooled = (w@x).view(len(x),8,3,384)
    return torch.einsum('bqlc,lcd->bqd',pooled*mix[...,None],value)


class DualQuery(nn.Module):
    def __init__(self, base):
        super().__init__()
        h = WIDTH
        self.keys = nn.Parameter(torch.randn(3,h,384)/math.sqrt(384))
        self.values = nn.Parameter(torch.randn(3,384,h)/math.sqrt(384))
        self.slots = nn.Parameter(torch.empty(2,8,h))
        for table in self.slots.unbind(0):
            nn.init.orthogonal_(table,gain=math.sqrt(h))
        self.ctx = nn.Linear(192,h,bias=False)
        self.scene = nn.Linear(384,h,bias=False)
        self.alpha = nn.Parameter(torch.randn(8,21)/math.sqrt(21))
        self.beta = nn.Parameter(torch.randn(8,21)/math.sqrt(21))
        self.initial = nn.Linear(2*h,h,bias=False)
        self.follow = nn.Linear(2*h,h,bias=False)
        self.depth = nn.ModuleList([nn.Linear(h,3,bias=False) for _ in range(2)])
        self.pos = nn.Parameter(torch.zeros(8,6))
        self.rel = nn.Parameter(torch.zeros(8,6))
        self.cover = nn.Parameter(torch.zeros(8))
        self.null = nn.Parameter(torch.full((2,8),-2.))
        self.direction = nn.Parameter(torch.randn(2,8,h))
        self.scale = nn.Parameter(torch.zeros(4))
        self.pair = nn.Linear(h,6,bias=False)
        self.factor = copy.deepcopy(base.factor)
        self.combos = copy.deepcopy(base.combos)

    def query(self, index, slot, x, bias):
        q = F.layer_norm(slot,(WIDTH,))
        mix = self.depth[index](q).softmax(-1)
        key = torch.einsum('bqd,ldc->bqlc',q,self.keys)
        kernel = (key * mix[...,None]).flatten(2)/math.sqrt(WIDTH)
        logits = kernel@x.transpose(1,2) + bias
        w = logits.softmax(-1)
        live = (logits.logsumexp(-1)-math.log(x.shape[1])-self.null[index]).sigmoid()
        u = by_layer(x,w,mix,self.values)*live[...,None]
        return u,w,live,mix

    def evidence(self, i, u, live):
        # Zero values give exactly zero positive and negative evidence, even with unequal nulls.
        rms2 = u.square().mean(-1)
        strength = rms2/(rms2+.0025)
        v = u*torch.rsqrt(rms2[...,None]+.0025)
        score = (F.normalize(self.direction[i],dim=-1)*v).sum(-1)
        return live*strength*score.sigmoid(), v*live[...,None]

    def forward(self, x, geo, ctx, mode, progress=1., change='', donor=None):
        require(mode in ARMS,'Unknown arm')
        nodes, centered, spatial, prob = [v.detach() for v in ctx]
        use_r = mode not in ('static','without_reason') and change!='cut_context'
        use_g = mode!='static'
        fb = mode not in ('static','parallel') and change!='preplan'
        ortho = mode in ('residual','complement') and change not in ('no_orth','preplan')
        scene = self.scene(x[:,:,-384:].mean(1))[:,None].expand(-1,8,-1)
        reason = (self.alpha*centered[:,None]+self.beta)@self.ctx(nodes)
        shift = self.initial(torch.cat((scene*float(use_g),reason*float(use_r)),2))*progress
        pos = self.pos@geo.T if change!='no_geo' else 0.
        u1,w1,m1,l1 = self.query(0,self.slots[0]+shift,x,pos)
        prior,prev,pm,pl = u1,w1,m1,l1
        if change=='swap_feedback':
            prior,prev,pm,pl = (v[donor] for v in (u1,w1,m1,l1))
        other = prior.roll(4,1) if change!='no_opponent' else torch.zeros_like(prior)
        update = self.follow(F.layer_norm(torch.cat([prior,other],2),(2*WIDTH,)))
        strength = float(fb)*progress
        query = self.slots[1]+shift+strength*update
        gamma = self.depth[1](F.layer_norm(query,(WIDTH,))).softmax(-1)
        cover = F.cosine_similarity(pl.detach(),gamma,dim=2)*2.*self.cover.sigmoid()*pm.detach()
        mask = prev.detach()/prev.detach().amax(-1,keepdim=True).clamp_min(1.e-8)
        bias = -cover[...,None]*mask
        if change not in ('no_geo','no_opponent'):
            center = (prev.detach().roll(4,1)@geo[:,:2])[:,:,None]
            dx,dy = (geo[:,:2]-center).unbind(-1)
            rel = torch.stack((dx,dy,(dx*dx+dy*dy).sqrt(),dx*dx,dy*dy,dx*dy),-1)
            bias = bias + (rel*self.rel[:,None]).sum(-1)*pm.detach().roll(4,1)[...,None]
        u2,w2,m2,l2 = self.query(1,query,x,bias*strength)
        if ortho and progress:
            with torch.no_grad():
                pi = (prob.clamp_min(1.e-7).log()[:,None]+self.beta.detach()).softmax(-1)
                ref = by_layer(x,pi@spatial,pl,self.values) if use_r else torch.zeros_like(prior)
            u2 = torch.lerp(u2,remove_basis(u2,prior,ref),progress)
        e1,v1 = self.evidence(0,u1,m1)
        e2,v2 = self.evidence(1,u2,m2)
        if change=='first_only':
            e2,v2 = torch.zeros_like(e2),torch.zeros_like(v2)
        pos,neg = (e1+e2).chunk(2,1)
        visual = 6.*self.scale.sigmoid()*(pos-neg)
        pair = self.pair((v1+v2).mean(1))
        return dict(visual=visual,pair=pair,att1=w1,att2=w2,first=u1,second=u2,
                    live=torch.stack((m1,m2),1),layers=torch.stack((l1,l2),1),
                    bc=torch.stack((overlap(w1,l1),overlap(w2,l2)),1),evidence=torch.stack((e1,e2),1))


@torch.no_grad()
def context(f,d,head,raw,r):
    logits,att,nodes = f.track(head.r,raw.flatten(1,2),head.geo)
    require(torch.equal(logits+head.bias,r),'Unpaired reason context')
    return nodes,d.center(r,head.prior[4:].logit()),att,r.sigmoid()


def predict(d,head,net,r,readout,link=True):
    effect = d.center(r,head.prior[4:].logit())@(head.signs*F.softplus(net.factor)).T
    unary = readout['visual']+effect if link else readout['visual']
    energy = unary@head.states.T+readout['pair']@head.cross.T+net.combos
    return dict(z=torch.cat([d.marginal(energy,head.states),r.detach()],1),energy=energy)


def build(d,ex,ref,exchange,spec,device):
    counts = np.asarray(spec['counts'])
    freq = torch.tensor(counts/counts.sum(),dtype=torch.float32)
    head = d.build(ex,exchange,torch.tensor(spec['priors']),freq,ref.polarities())['open']['field']
    template = DualQuery(head)
    nets = nn.ModuleDict({k:copy.deepcopy(template) for k in ARMS}).to(device)
    head = head.to(device)
    opt = torch.optim.AdamW([dict(params=head.parameters()),dict(params=nets.parameters())],weight_decay=.03)
    return head,nets,opt


def step(f,d,ex,head,nets,opt,raw,y,t,audit):
    rate = f.schedule(t)[0]
    progress = min(1.,max(0.,(t-STEPS)/STEPS))
    for group in opt.param_groups:
        group['lr'] = rate
    opt.zero_grad(set_to_none=True)
    pred = head(raw)
    ref = d.losses(pred,y,head.prior)[0].mean()+.20*ex.ranking(pred['z'],y)
    ref.backward()
    diag = {'base':torch.cat([ref.detach().view(1),f.clip(head)])}
    r = pred['z'].detach()[:,4:]
    ctx = context(f,d,head,raw,r)
    x = normalize(raw)
    if audit:
        saved = [p.grad.clone() for p in head.parameters()]
    paths = {}
    for name,net in nets.items():
        q = net(x,head.geo,ctx,name,progress)
        out = predict(d,head,net,r,q)
        task = d.losses(out,y,head.prior)[0].mean()+.20*ex.ranking(out['z'],y)
        if audit:
            if not progress:
                if name=='static':
                    control = out['z'].detach()
                require(torch.equal(control,out['z']),'Warmup pairing')
            params = [net.ctx.weight,net.scene.weight,net.follow.weight,net.values,net.direction]
            probes = torch.autograd.grad(task,params,retain_graph=True)
            measures = [g.norm() for g in probes[:-1]]+[g.norm() for g in probes[-1]]
            paths[name] = torch.stack(measures).tolist()
            flags = [v>0 for v in paths[name]]
            require(flags==[progress>0 and name not in ('static','without_reason'),
                            progress>0 and name!='static',progress>0 and name not in ('static','parallel'),
                            True,True,True],'Inactive or contaminated path '+name)
        comp = q['bc'].mean()
        loss = task+(.05*progress if name=='complement' else 0.)*comp
        loss.backward()
        grad = nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        diag[name] = torch.stack([task.detach(),comp.detach(),grad,q['live'].detach().mean(),
                                  q['visual'].detach().abs().mean(),q['second'].detach().norm(dim=-1).mean()])
    if audit:
        require(all(torch.equal(v,p.grad) for v,p in zip(saved,head.parameters())),'Action wrote into reason or baseline')
        require(all(torch.isfinite(v).all() for v in diag.values()),'Nonfinite training probe')
    opt.step()
    return diag,paths,[rate,progress]


def jsd(a,b):
    mid = (.5*(a+b)).clamp_min(1.e-20).log()
    return .5*sum((p*(p.clamp_min(1.e-20).log()-mid)).sum(-1) for p in (a,b))


@torch.no_grad()
def observe(f,d,head,nets,raw,group,detail):
    b = head(raw)['z']
    r = b[:,4:]
    ctx = context(f,d,head,raw,r)
    x = normalize(raw)
    out = dict(base=b)
    if detail:
        dist = torch.cdist(r.sigmoid(),r.sigmoid()).masked_fill(group[:,None]==group[None,:],torch.inf)
        j = dist.argmin(1)
        require((group[j]!=group).all(),'Same-source donor')
        out['donor_idx'] = j
        out['donor_group'] = group[j]
    for mode,net in nets.items():
        def compute(value=x,change='',context_in=ctx):
            q = net(value,head.geo,context_in,mode,change=change,donor=j if detail else None)
            return predict(d,head,net,r,q)['z'][:,:4],q
        out[mode],q = compute()
        if not detail:
            continue
        for field in ('visual','live','bc','layers','evidence'):
            out[mode+'_'+field] = q[field]
        out[mode+'_first_only'] = compute(change='first_only')[0]
        out[mode+'_no_bridge'] = predict(d,head,net,r,q,False)['z'][:,:4]
        if mode in ('feedback','residual','complement'):
            zero = compute(value=torch.zeros_like(x))[1]
            require(all(torch.count_nonzero(zero[k])==0 for k in ('visual','pair','evidence')),'Zero-content leak')
            for change in ('cut_context','preplan','no_geo','swap_feedback','no_opponent','no_orth'):
                a,p = compute(change=change)
                out[mode+'_'+change] = a
                if change in ('swap_feedback','preplan','cut_context'):
                    out[mode+'_'+change+'_jsd'] = jsd(p['att2'],q['att2'])
                if change=='swap_feedback':
                    require(torch.equal(q['att1'],p['att1']),'Swapped first read directly')
            out[mode+'_foreign_context'] = compute(context_in=tuple(z[j] for z in ctx))[0]
            out[mode+'_donor'],foreign = compute(value=x[j])
            out[mode+'_donor_visual'] = foreign['visual']
            out[mode+'_image_jsd'] = jsd(q['att2'],q['att2'][j])
            out[mode+'_centers'] = torch.stack([q[k]@head.geo[:,:2] for k in ('att1','att2')],1)
            out[mode+'_cos'] = F.cosine_similarity(q['first'],q['second'],dim=-1)
            out[mode+'_scale'] = 6.*net.scale.sigmoid().expand(len(x),-1)
    return out


@torch.no_grad()
def evaluate(root,tag,f,d,ref,head,nets,dino,loader,ds,ids,groups,parent,observer=observe):
    from fate_oia.engine.ci26_base import log,truth
    from fate_oia.engine.train_ci26 import check_batch_names
    from fate_oia.engine.ci27_replay import atomic_npz
    names = [ds.samples[i].file_name for i in ids]
    pos,rows = 0,{}
    head.eval()
    nets.eval()
    for batch in loader.order(ids):
        n = check_batch_names([batch],names,pos)
        raw = ref.encode(dino,batch).float()
        group = torch.as_tensor(groups[ids[pos:pos+n]],device=raw.device)
        out = observer(f,d,head,nets,raw,group,tag=='outer')
        out['y'] = truth(batch).bool()
        for k,v in out.items():
            rows.setdefault(k,[]).append(v.cpu().numpy())
        pos += n
        if pos%900==0 or pos==len(ids):
            log(root,'eval',tag=tag,n=pos)
    arr = {k:np.concatenate(v) for k,v in rows.items()}
    with np.load(parent/(tag+'.npz'),allow_pickle=False) as old:
        require(pos==len(ids) and np.array_equal(old['names'],names) and np.array_equal(old['idx'],ids) and
                all(np.array_equal(old[k],arr[k]) for k in ('base','y')) and
                all(np.isfinite(v).all() for v in arr.values()),'Historical prediction or row drift')
    log(root,'paired',tag=tag,n=pos,exact=True)
    return atomic_npz(root/(tag+'.npz'),idx=np.array(ids),names=np.array(names),group=groups[ids],**arr)


def trainer(root,source,exchange,addon,fork,resume,trial=None):
    from fate_oia.engine.ci26_base import (OrderedImages,atomic,digest_state,file_sha256,load,log,
                                         make_base,object_sha256,seed_all,truth)
    from fate_oia.engine.ci27_data import data,load_plan,split_indices
    from fate_oia.engine.train_ci26 import source_id,shuffled,check_batch_names,verify_space
    parent = Path('../ci28_fork01')
    m,end = [read(parent/k) for k in ('manifest.json','COMPLETE.json')]
    spec = read(Path('../ci28_exchange01/manifest.json'))
    scan = Path('../ci27_scan01/data.json')
    require(m['identity']==end['identity'] and not m['test'] and not end['test'] and end['steps']==4*STEPS and
            m['script']==file_sha256(fork) and m['source']==source_id() and m['scan']==file_sha256(scan) and
            m['ref']==file_sha256(source) and m['exchange']==file_sha256(exchange) and m['addon']==file_sha256(addon)
            and all(file_sha256(parent/(k+'.npz'))==v for k,v in end['files'].items()),'Unpaired control')
    f,d,ex = [module(p,name) for p,name in ((fork,'fork'),(addon,'demand'),(exchange,'exchange'))]
    ref = ex.load_source(source)
    cfg,opt,ds,_ = data()
    g,split = load_plan(scan,ds)
    groups = np.unique(g,return_inverse=True)[1].reshape(-1)
    fit,cal,outer = split_indices(g,split,4)
    fit = sorted(set(fit)-set(cal))
    outer = shuffled(outer,23275)
    require([len(fit),len(cal),len(outer)]==[11646,1312,3124] and
            [object_sha256(x) for x in (fit,cal,outer)]==m['split'],'Membership')
    seed_all(SEED)
    dino = make_base(cfg,opt).foundation.dino.eval().requires_grad_(False)
    seed_all(SEED)
    if trial is None:
        head,nets,optim = build(d,ex,ref,exchange,spec,'cuda')
        run_step,observer,design,script = step,observe,DESIGN,Path(__file__)
    else:
        fit_y = torch.tensor([ds.samples[i].action+ds.samples[i].reason for i in fit],dtype=torch.float32)
        head,nets,optim = trial.build(d,ex,ref,exchange,spec,'cuda',fit_y)
        run_step,observer,design,script = trial.step,trial.observe,trial.DESIGN,Path(trial.__file__)
    hashes = lambda: {k:digest_state(v.state_dict()) for k,v in nets.items()}
    start_hash = hashes()
    require(digest_state(dino.state_dict())==m['backbone']==end['backbone'] and
            digest_state(head.state_dict())==m['head_start'] and len(set(start_hash.values()))==1,'Initialization')
    info = dict(script=file_sha256(script),source=m['source'],scan=m['scan'],parent=m['identity'],fork=m['script'],
                ref=m['ref'],exchange=m['exchange'],addon=m['addon'],initial=start_hash,head_start=m['head_start'],
                split=m['split'],backbone=m['backbone'],test=False,feature_cache=False,fit=len(fit),cal=len(cal),
                outer=len(outer),batch=30,seed=SEED,steps=STEPS,arms=list(nets.keys()),design=design,
                params={k:sum(p.numel() for p in v.parameters()) for k,v in nets.items()})
    if trial is not None:
        info.update(driver=file_sha256(Path(__file__)),fit_only=trial.statistics(fit_y))
    manifest = dict(identity=object_sha256(info),**info)
    path = root/'last.pth'
    verify_space(root,opt)
    start = 0
    if resume:
        require(read(root/'manifest.json')==manifest and not (root/'COMPLETE.json').exists(),'Resume protocol')
        if path.exists():
            ck = load(path)
            require(ck['identity']==manifest['identity'] and 0<ck['step']<=4*STEPS,'Bad checkpoint')
            head.load_state_dict(ck['head'])
            nets.load_state_dict(ck['nets'])
            optim.load_state_dict(ck['optimizer'])
            start = ck['step']
            del ck
            log(root,'resume',step=start)
    else:
        atomic(root/'manifest.json',manifest)
        log(root,'init',identity=manifest['identity'],params=info['params'])
    ref_rows = {v['epoch']:v for v in map(json.loads,(parent/'events.jsonl').read_bytes().splitlines()) if v['event']=='coverage'}
    loader = OrderedImages(ds,cfg,30,4,SEED)
    for ep in range(start//STEPS,4):
        order = shuffled(fit,SEED+ep+1)
        names = [ds.samples[i].file_name for i in order]
        pos = max(0,(start-ep*STEPS)*30)
        head.train()
        nets.train()
        for j,batch in enumerate(loader.order(order[pos:]),pos//30):
            n = check_batch_names([batch],names,pos)
            t = ep*STEPS+j+1
            raw = ref.encode(dino,batch).float()
            diag,paths,rates = run_step(f,d,ex,head,nets,optim,raw,truth(batch).cuda(),t,j==0)
            pos += n
            if j%60==0 or pos==len(fit):
                log(root,'update',epoch=ep+1,n=pos,step=t,paths=paths,schedule=rates,
                    diag={k:v.tolist() for k,v in diag.items()},peak_mib=torch.cuda.max_memory_reserved()//2**20)
            if pos==len(fit):
                q = ref_rows[ep+1]
                states = hashes()
                require(digest_state(head.state_dict())==q['head'] and object_sha256(order)==q['order'] and
                        len(set(states.values()))==(1 if ep==0 else len(nets)),'Historical or arm pairing broken')
                log(root,'coverage',epoch=ep+1,n=pos,step=t,order=q['order'],head=q['head'],branches=states)
            if t in (1,STEPS+1) or j%100==99 or pos==len(fit):
                verify_space(root,opt)
                atomic(path,dict(identity=manifest['identity'],step=t,head=head.state_dict(),nets=nets.state_dict(),
                                 optimizer=optim.state_dict()))
        require(pos==len(fit),'Incomplete epoch')
    weights = digest_state([head.state_dict(),nets.state_dict()])
    ck = load(path)
    require(ck['identity']==manifest['identity'] and ck['step']==4*STEPS and digest_state([ck['head'],ck['nets']])==weights,
            'Final checkpoint')
    head.load_state_dict(ck['head'])
    nets.load_state_dict(ck['nets'])
    del ck
    files = {tag:evaluate(root,tag,f,d,ref,head,nets,dino,loader,ds,ids,groups,parent,observer)
             for tag,ids in [('cal',cal),('seen',shuffled(fit,SEED+101)[:len(cal)]),('outer',outer)]}
    require(digest_state([head.state_dict(),nets.state_dict()])==weights and digest_state(dino.state_dict())==m['backbone'],
            'Evaluation changed model')
    atomic(root/'COMPLETE.json',dict(identity=manifest['identity'],files=files,weights=weights,test=False,n=len(outer),
                                    steps=4*STEPS,checkpoint=file_sha256(path)))
    log(root,'complete',n=len(outer),steps=4*STEPS,weights=weights)


if __name__=='__main__':
    import msvcrt
    parser = argparse.ArgumentParser()
    for key in ('root','source','exchange','addon','fork'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--resume',action='store_true')
    args = parser.parse_args()
    args.root.mkdir(exist_ok=args.resume)
    with (args.root/'lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            trainer(**vars(args))
        except Exception as exc:
            from fate_oia.engine.ci26_base import log
            log(args.root,'failed',error=type(exc).__name__,message=str(exc)[:500])
            raise
