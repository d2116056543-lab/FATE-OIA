"""Paired transfer from a common first epoch. RGB only, no test selection or feature archive."""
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


ARMS = ('frozen', 'roles', 'joint', 'guided', 'projected')
ADAPTED = ARMS[2:]
GUIDED = ('roles','guided','projected')
STEPS = 389
SEED = 282113
LR = .00075
TAIL_LR = .000012
DESIGN = dict(epochs=4, shared_first_epoch=True, ramp='epoch 2',
    role_order=['U+/N-', 'U+/U-', 'S+/N-', 'S+/U-'], risk_cap=2.,
    extra_action_rank=.12, extra_same_action_rank=.12, rho=1.5,
    training_only='Opposite true action pairs with role strata; condition explicit reason contrasts on equal actions.',
    inference='One RGB; common split track head. No group, label, prototype or teacher inputs.',
    control='2x2 frozen/adapted and ordinary/stratified plus guided with token conflict projection')


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    return json.loads(path.read_bytes())


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def schedule(t):
    r = t/(4*STEPS)
    phase = max(0.,r-.08)/.92
    head = LR*min(1.,r/.08)*(.55+.45*math.cos(math.pi*phase))
    u = max(0., (t-STEPS)/(3*STEPS))
    tail = TAIL_LR*min(1.,u/.08)*(.55+.45*math.cos(math.pi*max(0.,u-.08)/.92))
    return head,tail,min(1.,3*u)


@torch.no_grad()
def prefix(backbone, images):
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=images.is_cuda):
        h = backbone.prepare_tokens(images)
        shallow = []
        for i, block in enumerate(backbone.blocks[:7],1):
            h = block(h)
            if i in (3,7):
                shallow.append(backbone.norm(h)[:,1:])
    return h,shallow


def finish(ref, backbone, blocks, cached):
    # Only the in-flight minibatch shares a frozen prefix. Never detach the adapted top level.
    h, shallow = cached
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=h.is_cuda):
        for block in blocks:
            h = block(h)
        deep = backbone.norm(h)[:,1:]
    return ref.reducer(torch.stack([*shallow,deep],1)).float()


def groups(head):
    reason = [*head.r.parameters(),head.bias]
    keys = {id(k) for k in reason}
    return [p for p in head.parameters() if id(p) not in keys],reason


def build(d, ex, ref, exchange, spec, backbone):
    counts = np.asarray(spec['counts'])
    prior = torch.tensor(spec['priors'])
    freq = torch.tensor(counts/counts.sum(),dtype=torch.float32)
    net = d.build(ex,exchange,prior,freq,ref.polarities())['open']['field']
    heads = nn.ModuleDict({k:copy.deepcopy(net) for k in ARMS}).to(next(backbone.parameters()).device)
    tails = nn.ModuleDict({k:copy.deepcopy(backbone.blocks[7:11]).eval().requires_grad_(True) for k in ADAPTED})
    require(all(len(tail)==4 for tail in tails.values()) and not any(p.requires_grad for p in backbone.parameters()),
            'Trainable tail or frozen prefix')
    optim = torch.optim.AdamW([dict(params=heads.parameters(),lr=LR,weight_decay=.03),
                               dict(params=tails.parameters(),lr=TAIL_LR,weight_decay=.03)])
    return heads,tails,optim


def strata(y):
    reasons = y[:,13:].reshape(len(y),2,2,3).bool().any(-1)
    support, adverse = reasons.unbind(1)
    unknown = ~(support|adverse)
    action = y[:,2:4].bool()
    row = torch.stack((unknown, support),2) & action[:,:,None]
    col = torch.stack((adverse & ~support, unknown),2) & ~action[:,:,None]
    return row,col


def prior_mass(y):
    row,col = strata(y)
    counts = (row.sum(0)[:,:,None]*col.sum(0)[:,None,:]).flatten(1).float()
    return counts/counts.sum(1,keepdim=True).clamp_min(1)


def supervision(z, y, groups_idx, anchor, mass):
    # No comparison between same-action samples for the action loss. Roles never define a target.
    row,col = strata(y)
    cross = groups_idx[:,None]!=groups_idx[None,:]
    cells = ((row[:,None,:,:,None]&col[None,:,:,None,:]).flatten(3)&cross[:,:,None,None]).float()
    focus = 1+torch.sigmoid(2*(anchor[None,:,2:4]-anchor[:,None,2:4]))
    weighted = cells*focus[...,None]
    den = weighted.sum((0,1))
    pair = F.softplus(z[None,:,2:4]-z[:,None,2:4])
    risk = (weighted*pair[...,None]).sum((0,1))/den.clamp_min(1.)
    # A cell's risk tilts its training prior only up to 2x. A missing cell has zero mass.
    weights = mass*(den>0)*(2*risk.detach()).clamp_max(math.log(DESIGN['risk_cap'])).exp()
    weights = weights/weights.sum(1,keepdim=True).clamp_min(1.e-8)
    a = (weights*risk).sum(1).mean()
    same = (y[:,None,:4]==y[None,:,:4]).all(2)&cross
    positive = y[:,4:].bool()
    eligible = positive[:,None]&~positive[None,:]&same[:,:,None]
    reason = F.softplus(z[None,:,4:]-z[:,None,4:])
    nr = eligible.sum((0,1))
    r = ((eligible*reason).sum((0,1))/nr.clamp_min(1)).mean()
    return a,r,torch.cat((cells.sum((0,1)).flatten(),weights.flatten(),nr.float()))


def project(action, reason):
    # Project in float32 at the last token interface, not in parameter space.
    aa = action.float()
    rr = reason.float()
    dot = (aa*rr).sum(-1,keepdim=True)
    denom = rr.square().sum(-1,keepdim=True)
    safe = aa - dot.clamp_max(0.)/denom.clamp_min(1.e-30)*rr
    nr,na = rr.norm(),safe.norm()
    scale = torch.where(nr>0,(DESIGN['rho']*nr/na.clamp_min(1.e-20)).clamp_max(1.),nr.new_ones(()))
    kept = scale*safe
    after = (kept*rr).sum(-1)
    stats = torch.stack(((dot<0).float().mean(),aa.norm(),nr,kept.norm(),scale,
                         (aa-kept).norm()/aa.norm().clamp_min(1.e-20),after.min(),(after< -1.e-10).float().mean()))
    return kept+rr,stats


def losses(d, ex, pred, y, prior):
    z = pred['z']
    state = (y[:,:4].long()*(1<<torch.arange(4,device=y.device))).sum(1)
    ce = F.cross_entropy(pred['energy'],state,reduction='none')
    reasons = d.losses(pred,y,prior)[1][:,4:].mean(1)
    w = ((y[:,None]>0)&(y[None,:]==0)).float()
    rank = (w*F.softplus(z[None,:]-z[:,None])).sum((0,1))/w.sum((0,1)).clamp_min(1.e-6)
    return ce.mean()+.10*rank[:4].mean(),4*reasons.mean()+.10*rank[4:].mean()


def rank_pressure(base,extra,param):
    v,w = [torch.autograd.grad(loss,param,retain_graph=True)[0].detach().flatten() for loss in (base,extra)]
    return torch.stack((v.norm(),w.norm(),w.norm()/v.norm().clamp_min(1.e-20),
                        F.cosine_similarity(v,w,dim=0)))


def step(heads,tails,optimizer,dino,ref,ex,d,batch,y,group,t,check,mass,totals=None):
    head_lr,tail_lr,strength = schedule(t)
    optimizer.param_groups[0]['lr'] = head_lr
    optimizer.param_groups[1]['lr'] = tail_lr
    optimizer.zero_grad(set_to_none=True)
    backbone = dino.backbone
    cache = prefix(backbone,batch['image'].to(y.device,non_blocking=True))
    base = finish(ref,backbone,backbone.blocks[7:11],cache)
    if check and y.is_cuda:
        require(torch.equal(base,ref.encode(dino,batch).float()), 'Split encoder differs from previous public DINO')
    paths,diag = {},{}
    for arm,head in heads.items():
        adapting = strength>0 and arm in ADAPTED
        guided = strength>0 and arm in GUIDED
        raw = finish(ref,backbone,tails[arm],cache) if adapting else base
        if t==STEPS+1 and adapting:
            require(torch.equal(raw,base),'First tail input mismatch')
        pred = head(raw)
        if arm=='frozen':
            anchor = pred['z'].detach()
        if check and t<=STEPS+1:
            require(torch.equal(pred['z'],anchor),'Different paired start')
        if check and adapting:
            paths[arm] = check_paths(pred,head,tails[arm],y,d)
        a,r = losses(d,ex,pred,y,head.prior)
        extra = a.new_zeros(2)
        if guided:
            la,lr,counts = supervision(pred['z'],y,group,anchor,mass)
            da = strength*DESIGN['extra_action_rank']*la
            dr = strength*DESIGN['extra_same_action_rank']*lr
            if totals is not None:
                totals[GUIDED.index(arm)].add_(torch.cat((counts[:8],counts[16:])).detach().long())
            if check or (t-1)%STEPS%60==0 or t%STEPS==0:
                paths[arm+'_pressure'] = torch.stack((rank_pressure(a,da,head.a.readout),
                                                      rank_pressure(r,dr,head.r.readout))).tolist()
            a = a+da
            r = r+dr
            extra = torch.stack((la.detach(),lr.detach()))
            if check:
                paths[arm+'_exposure'] = counts.tolist()
        plain = d.losses(pred,y,head.prior)[0].mean()+.20*ex.ranking(pred['z'],y)
        if check and not guided:
            require(torch.allclose(a+r,plain,rtol=1.e-6,atol=1.e-6),'Unexpected task scale')
        correction = a.new_zeros(8)
        if adapting and arm=='projected':
            ga = torch.autograd.grad(a,raw,retain_graph=True)[0][...,768:].contiguous()
            gr = torch.autograd.grad(r,raw,retain_graph=True)[0][...,768:].contiguous()
            replacement,correction = project(ga,gr)
            if check:
                require(correction[2]>0 and correction[3]<=DESIGN['rho']*correction[2]+1.e-6 and
                        correction[-1]==0 and torch.isfinite(correction).all(), 'Unsafe token projection')
            def replace(gradient):
                return torch.cat((gradient[...,:768],replacement),-1)
            hook = raw.register_hook(replace)
            (a+r).backward()
            hook.remove()
            del ga,gr,replacement
        elif guided:
            (a+r).backward()
        else:
            plain.backward()
        norms = [nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True) for params in groups(head)]
        if adapting:
            norms.append(nn.utils.clip_grad_norm_(tails[arm].parameters(),1.,error_if_nonfinite=True))
        if check:
            require(all(v>0 for v in norms) and not any(p.grad is not None for p in backbone.parameters()),
                    'Failed gradient ownership')
        diag[arm] = torch.cat((torch.stack((a.detach(),r.detach())),extra,correction,torch.stack(norms))).detach()
        del raw,pred,plain,a,r
    optimizer.step()
    if check or (t-1)%STEPS%60==0 or t%STEPS==0:
        diag = {k:v.tolist() for k,v in diag.items()}
    return diag,paths


def check_paths(pred, head, blocks, target, d):
    # Audit both tasks at the actual shared input to the read head and at the first updated block.
    action = F.cross_entropy(pred['energy'], (target[:,:4].long()*(1<<torch.arange(4,device=target.device))).sum(1))
    reason = d.losses(pred,target,head.prior)[1][:,4:].mean()
    require(torch.autograd.grad(action,head.r.readout,allow_unused=True,retain_graph=True)[0] is None,
            'Direct action gradient entered reason readout')
    params = [block.attn.qkv.weight for block in blocks]
    result = []
    for loss in (action,reason):
        grad = torch.autograd.grad(loss,params,retain_graph=True)
        norms = torch.stack([x.norm() for x in grad])
        require(torch.isfinite(norms).all() and (norms>0).all(), 'Blocked task in DINO tail')
        result.append(norms.tolist())
    return result


@torch.no_grad()
def drift(tail, original):
    vals = []
    for b, a in zip(tail,original):
        params = list(zip(b.parameters(),a.parameters()))
        num = sum((p-q).square().sum() for p,q in params)
        den = sum(q.square().sum() for p,q in params)
        vals.append((num/den).sqrt())
    return torch.stack(vals).tolist()


def trainer(root, source, exchange, addon, resume):
    from fate_oia.engine.ci26_base import OrderedImages, atomic, digest_state, file_sha256, load, log, make_base, object_sha256, seed_all, truth
    from fate_oia.engine.ci27_data import data, load_plan, split_indices
    from fate_oia.engine.train_ci26 import source_id, shuffled, check_batch_names, verify_space
    parent = Path('../ci28_demand02')
    m, end = [read(parent/k) for k in ('manifest.json','COMPLETE.json')]
    upstream = read(Path('../ci28_exchange01/manifest.json'))
    scan = Path('../ci27_scan01/data.json')
    require(m['identity']==end['identity'] and upstream['identity']==m['parent'] and
            m['source']==source_id() and m['seed']==SEED and m['scan']==file_sha256(scan) and
            not end['test'] and m['ref']==file_sha256(source) and m['exchange']==file_sha256(exchange)
            and m['addon']==file_sha256(addon), 'Parent or source mismatch')
    require(all(file_sha256(parent/(k+'.npz'))==v for k,v in end['files'].items()), 'Changed control')
    ex, d = module(exchange,'exchange'), module(addon,'demand')
    ref = ex.load_source(source)
    cfg, opt, ds, _ = data()
    g, split = load_plan(scan,ds)
    source_group = np.unique(g,return_inverse=True)[1].reshape(-1)
    fit,cal,outer = split_indices(g,split,4)
    fit = sorted(set(fit)-set(cal))
    fit_labels = torch.tensor([ds.samples[i].action+ds.samples[i].reason for i in fit],dtype=torch.float32)
    mass = prior_mass(fit_labels).cuda()
    outer = shuffled(outer,23275)
    require([len(fit),len(cal),len(outer)]==[11646,1312,3124] and
            [object_sha256(x) for x in (fit,cal,outer)]==m['split'], 'Training memberships')
    seed_all(SEED)
    dino = make_base(cfg,opt).foundation.dino.eval().requires_grad_(False)
    require(digest_state(dino.state_dict())==end['backbone'] and
            all(block.attn.ci26_fast for block in dino.backbone.blocks[:11]), 'Public backbone')
    seed_all(SEED)
    backbone = dino.backbone
    heads,tails,optimizer = build(d,ex,ref,exchange,upstream,backbone)
    frozen = backbone.blocks[7:11]
    initial = digest_state(frozen.state_dict())
    require(all(digest_state(tail.state_dict())==initial for tail in tails.values()), 'Nonzero initial perturbation')
    head_start = digest_state(heads['frozen'].state_dict())
    require(all(digest_state(h.state_dict())==head_start for h in heads.values()), 'Head starts differ')
    info = dict(script=file_sha256(Path(__file__)),source=m['source'],ref=m['ref'],exchange=m['exchange'],
        addon=m['addon'],parent=m['identity'],scan=m['scan'],split=m['split'],backbone=end['backbone'],
        test=False,feature_cache=False,batch=30,seed=SEED,steps=STEPS,epochs=4,fit=len(fit),cal=len(cal),
        outer=len(outer),arms=list(ARMS),lr=LR,tail_lr=TAIL_LR,wd=.03,initial=initial,head_start=head_start,
        blocks=[8,9,10,11],tail_params=sum(p.numel() for p in tails['joint'].parameters()),
        head_params=sum(p.numel() for p in heads['frozen'].parameters()),design=DESIGN,mass=mass.tolist(),
        selection='epoch 4 only; train-side only; no test selection')
    key = object_sha256(info)
    manifest = dict(identity=key,**info)
    ckfile = root/'last.pth'
    verify_space(root,opt)
    start = 0
    totals = torch.zeros(len(GUIDED),29,dtype=torch.long,device='cuda')
    if resume:
        require(read(root/'manifest.json')==manifest and not (root/'COMPLETE.json').exists(), 'Resume mismatch')
        if ckfile.exists():
            ck = load(ckfile)
            require(ck['identity']==key, 'Checkpoint identity')
            heads.load_state_dict(ck['heads'])
            tails.load_state_dict(ck['tails'])
            optimizer.load_state_dict(ck['optimizer'])
            totals.copy_(ck['totals'])
            start = ck['step']
            del ck
            log(root,'resume',step=start)
    else:
        atomic(root/'manifest.json',manifest)
        log(root,'init',identity=key,head=head_start,tail=initial,params=[info['head_params'],info['tail_params']])
    loader = OrderedImages(ds,cfg,30,4,SEED)
    reference = [json.loads(r) for r in (parent/'events.jsonl').read_bytes().splitlines() if b'"event":"coverage"' in r]
    for ep in range(start//STEPS,4):
        order = shuffled(fit,SEED+ep+1)
        names = [ds.samples[i].file_name for i in order]
        pos = max(0,(start-ep*STEPS)*30)
        heads.train()
        for j,batch in enumerate(loader.order(order[pos:]),pos//30):
            t = ep*STEPS+j+1
            n = check_batch_names([batch],names,pos)
            y = truth(batch).cuda()
            group = torch.tensor(source_group[order[pos:pos+n]],device='cuda')
            diag,paths = step(heads,tails,optimizer,dino,ref,ex,d,batch,y,group,t,j==0,mass,totals)
            pos += n
            if j==0:
                log(root,'gradient',step=t,epoch=ep+1,paths=paths)
            if j%60==0 or pos==len(fit):
                log(root,'update',epoch=ep+1,n=pos,step=t,scale=schedule(t),diag=diag,
                    pressure={arm:paths[arm+'_pressure'] for arm in GUIDED} if ep else {},
                    peak_mib=torch.cuda.max_memory_reserved()//2**20)
            if pos==len(fit):
                wh = {k:digest_state(h.state_dict()) for k,h in heads.items()}
                wt = {k:digest_state(h.state_dict()) for k,h in tails.items()}
                shift = {k:drift(tail,frozen) for k,tail in tails.items()}
                require((len(set(wh.values()))==1)==(ep==0) and all((v==initial)==(ep==0) for v in wt.values()),
                        'Training arms unexpectedly identical or different')
                require(len(set(wt.values()))==(1 if ep==0 else 3) and object_sha256(order)==reference[ep]['order'], 'Pair or order drift')
                log(root,'coverage',epoch=ep+1,n=pos,step=t,order=object_sha256(order),heads=wh,tails=wt,
                    drift=shift,old_head_equal=wh['frozen']==reference[ep]['fields'][0])
            if t in (1,STEPS+1) or j%100==99 or pos==len(fit):
                verify_space(root,opt)
                atomic(ckfile,dict(identity=key,step=t,heads=heads.state_dict(),tails=tails.state_dict(),
                                   totals=totals,optimizer=optimizer.state_dict()))
        require(pos==len(fit),'Training coverage')
    last = load(ckfile)
    weights = digest_state([heads.state_dict(),tails.state_dict()])
    require(last['identity']==key and last['step']==4*STEPS and torch.equal(last['totals'].cpu(),totals.cpu()) and
            digest_state([last['heads'],last['tails']])==weights,
            'Checkpoint mismatch')
    heads.load_state_dict(last['heads'])
    tails.load_state_dict(last['tails'])
    del last
    seen = shuffled(fit,SEED+101)[:len(cal)]
    files = {tag:evaluate(root,tag,heads,tails,dino,ref,ex,loader,ds,ids,source_group,parent)
             for tag,ids in [('cal',cal),('seen',seen),('outer',outer)]}
    require(digest_state([heads.state_dict(),tails.state_dict()])==weights and digest_state(dino.state_dict())==end['backbone'],
            'Evaluation updated weights')
    atomic(root/'COMPLETE.json',dict(identity=key,test=False,weights=weights,files=files,steps=4*STEPS,n=len(outer),
            exposures=dict(zip(GUIDED,totals.tolist())),backbone=end['backbone'],checkpoint=file_sha256(ckfile)))
    log(root,'complete',steps=4*STEPS,n=len(outer),weights=weights)


@torch.no_grad()
def evaluate(root, tag, heads, tails, dino, ref, ex, loader, ds, ids, groups_idx, parent):
    from fate_oia.engine.ci26_base import truth, log
    from fate_oia.engine.ci27_replay import atomic_npz
    from fate_oia.engine.train_ci26 import check_batch_names
    heads.eval()
    names = [ds.samples[i].file_name for i in ids]
    pos, rows = 0, {}
    backbone = dino.backbone
    for batch in loader.order(ids):
        n = check_batch_names([batch],names,pos)
        cache = prefix(backbone,batch['image'].cuda(non_blocking=True))
        raw0 = finish(ref,backbone,backbone.blocks[7:11],cache)
        out = dict(y=truth(batch).bool())
        for arm,head in heads.items():
            raw = raw0 if arm not in ADAPTED else finish(ref,backbone,tails[arm],cache)
            pred = head(raw)
            out[arm] = pred['z']
            if tag=='outer':
                # Hold visual activations and learned interaction energies fixed; cut only the explicit link.
                effect = torch.tanh(.5*(pred['z'][:,4:]-head.prior[4:].logit())) @ (head.signs*F.softplus(head.factor)).T
                out[arm+'_no_link'] = ex.act_logits(pred['energy']-effect@head.states.T,head.states)
                if arm in ADAPTED:
                    out[arm+'_old_tail'] = head(raw0)['z']
                    out[arm+'_old_head'] = heads['frozen'](raw)['z']
                    diff = (raw[...,768:]-raw0[...,768:]).square().mean((1,2,3))
                    out[arm+'_drift'] = (diff/raw0[...,768:].square().mean((1,2,3)).clamp_min(1.e-12)).sqrt()
        for k,v in out.items():
            rows.setdefault(k,[]).append(v.cpu().numpy())
        pos += n
        if pos%900==0 or pos==len(ids):
            log(root,'eval',tag=tag,n=pos)
    arr = {k:np.concatenate(v) for k,v in rows.items()}
    require(pos==len(ids) and all(np.isfinite(t).all() for t in arr.values()), 'Incomplete evaluation')
    if tag!='seen':
        with np.load(parent/(tag+'.npz'),allow_pickle=False) as old:
            require(np.array_equal(old['names'],names) and np.array_equal(old['y'],arr['y']), 'Historical rows')
            log(root,'frozen_replay',tag=tag,n=pos,exact=np.array_equal(arr['frozen'],old['open_g']),
                max_error=float(np.max(np.abs(arr['frozen']-old['open_g']))))
    return atomic_npz(root/(tag+'.npz'),names=np.array(names),idx=np.array(ids),group=groups_idx[ids],**arr)


if __name__=='__main__':
    import msvcrt
    parser = argparse.ArgumentParser()
    for arg in ('root','source','exchange','addon'):
        parser.add_argument('--'+arg,type=Path,required=True)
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
            log(args.root,'failed',error=type(exc).__name__,message=str(exc)[:550])
            raise
