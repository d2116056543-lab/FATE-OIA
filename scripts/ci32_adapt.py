"""Pilot-only: test whether reference-frame predicate gradients help the visual trunk."""
import argparse
import copy
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import ci29_parent as parent
from ci29_parent import SEED, check, read, sha
import ci30_audit as audit
from ci30_predicate import sigmoid, signed_readout, logit
from ci32_challenge import pair_stats
from ci32_ground import References, WEIGHT, FIELDS


KEYS=('baseline','plain','displaced','real')
FIELDS_USED=[0,1,2,3,7]
MEMBERS='69e6d28311d00a5891deefd282b5610dbeb6f0bc8c248217d5e02e75ee60fefb'
ANCHOR='2c63063d2d45642fd87c355ee2d7f084bbc89e097497fb6bf98e0737c38041ae'
DEPTHS=(9,10,11)
RANK=8
LR=.000075
CAP=.25
STEPS=389


class LoRA(nn.Module):
    def __init__(self):
        super().__init__()
        self.A=nn.Parameter(torch.empty(3,4,RANK,384).uniform_(-1/math.sqrt(384),1/math.sqrt(384)))
        self.B=nn.Parameter(torch.zeros(3,4,384,RANK))

    def weights(self,backbone):
        with torch.autocast('cuda',enabled=False):
            change=(16./RANK)*(self.B@self.A)
            return [{'attn.qkv.weight':backbone.blocks[i].attn.qkv.weight+d[:3].reshape(1152,384),
                     'attn.proj.weight':backbone.blocks[i].attn.proj.weight+d[3]}
                    for i,d in zip(DEPTHS,change)]

    @torch.no_grad()
    def merge(self,backbone):
        blocks=copy.deepcopy(backbone.blocks[9:])
        for b,w in zip(blocks,self.weights(backbone)):
            for name,value in w.items(): b.get_parameter(name).copy_(value)
        return blocks.eval()


@torch.no_grad()
def prefix(p,rgb):
    # Shared for the paired arms within this batch only; no features go to disk.
    with torch.autocast('cuda',dtype=torch.bfloat16):
        h=p.backbone.prepare(rgb); levels=[]
        for j in range(9):
            h=p.backbone.blocks[j](h)
            if j in (2,6): levels.append(p.backbone.norm(h)[:,5:])
    return h,levels


def top(p,ctx,adapter=None,merged=None):
    h=ctx[0]; weights=adapter.weights(p.backbone) if adapter is not None else None
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for index,j in enumerate(DEPTHS):
            block=p.backbone.blocks[j] if merged is None else merged[index]
            h=block(h) if weights is None else torch.func.functional_call(block,weights[index],(h,))
        return p.backbone.norm(h)[:,5:]


def connected_features(self,raw,geo):
    # Same arithmetic as the frozen local reader, but keep the path back to layer 12.
    u=self.proj(raw); mu=u.mean(2); diff=u-mu[:,:,None]
    std=(diff.square().mean(2)+1.e-6).sqrt()
    a,b=self.sketch(diff).chunk(2,-1)
    code=torch.cat((mu-mu.mean(1,keepdim=True),std,(a*b).mean(2),geo.expand(len(raw),-1,-1)),-1)
    return self.cell(code)


def task(p,ctx,last,connect=False,verify=False):
    raw=p.mod.source.reducer(torch.stack(ctx[1]+[last],1)).float()
    x=p.net['field'](raw); h=p.net['local']
    if not connect:
        g,v=p.mod.reader.propose(h,raw,x['z'])
        return p.mod.reader.update(p.mod.addon,h,x,g,v)
    with patch.object(p.mod.bass.Track,'features',connected_features):
        g,v=p.mod.reader.propose(h,raw,x['z'])
    a=h.a.aggregate(g[:,:4],v[:,:4],'dense')
    r=h.r.aggregate(g[:,4:],v[:,4:],'fixed')
    energy=x['energy']+a@h.states.T
    z=torch.cat((p.mod.addon.marginal(energy,h.states),x['z'][:,4:]+r),1)
    if verify:
        with torch.no_grad():
            u,t=p.mod.reader.propose(h,raw,x['z'])
            ref=p.mod.reader.update(p.mod.addon,h,x,u,t)
            check(torch.equal(ref['z'],z),'Connected and frozen forwards differ')
        for branch in (a,r,x['energy'],x['z'][:,4:]):
            vjp,=torch.autograd.grad(branch.square().mean(),last,retain_graph=True)
            check(vjp.norm()>0 and torch.isfinite(vjp).all(),'Disconnected head path')
    return dict(z=z,energy=energy)


def combine(main,side):
    m=torch.cat([v.flatten() for v in main]); s=torch.cat([v.flatten() for v in side])
    a,b=m.norm(),s.norm(); dot=m@s
    projected=s-dot.clamp_max(0.)/(a.square()+1.e-20)*m
    length=projected.norm(); clipped=projected*(CAP*a/(length+1.e-20)).clamp_max(1.)
    values=torch.stack((dot/(a*b+1.e-20),length/(b+1.e-20),clipped.norm()/(a+1.e-20),
                        (clipped@m)/(a.square()+1.e-20),a,b))
    return [x+d.view_as(x) for x,d in zip(main,clipped.split([x.numel() for x in main]))],values


def spatial_loss(head,tokens,y,valid):
    weight=tokens.new_tensor([WEIGHT[j] for j in FIELDS_USED],dtype=torch.float32)
    pred=head(tokens.float()).reshape(len(y),45,80,5)
    loss=F.binary_cross_entropy_with_logits(pred,y,pos_weight=weight,reduction='none')
    return (loss.mean((1,2))*valid).sum()/valid.sum().clamp_min(1)


def batches(rows,train=True):
    from fate_oia.engine.train_ci26 import shuffled
    order=shuffled(range(len(rows)),SEED+11) if train else list(range(len(rows)))
    indices=[x.tolist() for x in np.array_split(order,STEPS if train else math.ceil(len(rows)/30))]
    return torch.utils.data.DataLoader(References(rows),batch_sampler=indices,num_workers=2,pin_memory=True,
        generator=torch.Generator().manual_seed(SEED)),order


def initialize():
    module=LoRA(); probe=nn.Linear(384,5)
    adapters=nn.ModuleDict({k:copy.deepcopy(module) for k in KEYS[1:]}).cuda()
    # The diagnostic probes always see correct masks. A separate displaced
    # decoder supplies only the negative control's training gradient.
    probes=nn.ModuleDict({k:copy.deepcopy(probe) for k in (*KEYS,'wrong')}).cuda()
    return adapters,probes


def train(root,p,rows,adapters,probes,meta):
    from fate_oia.engine.ci26_base import OrderedImages,log,truth,atomic,object_sha256,digest_state
    from fate_oia.engine.train_ci26 import check_batch_names,shuffled,verify_space
    data=OrderedImages(p.ds,p.cfg,30,3,SEED)
    order=shuffled(p.fit,SEED+1); names=[p.ds.samples[j].file_name for j in order]
    aux,reference_order=batches(rows)
    opt=torch.optim.AdamW([dict(params=adapters.parameters(),lr=LR,weight_decay=.03),
                           dict(params=probes.parameters(),lr=.002,weight_decay=.02)])
    pos=0; seen=[]; metrics={k:[] for k in ('real','displaced')}
    diag=['cos','retention','relative_norm','relative_dot','task_norm','predicate_norm']
    check(len(set(names))==len(p.fit)==11646 and len(aux)==STEPS,'Membership')
    for step,(batch,(img,target,valid,idx)) in enumerate(zip(data.order(order),aux),1):
        n=check_batch_names([batch],names,pos);pos+=n;seen.extend(idx.tolist())
        factor=min(1.,step/30.)*(.55+.45*math.cos(math.pi*step/STEPS))
        opt.param_groups[0]['lr']=LR*factor; opt.param_groups[1]['lr']=.002*factor
        opt.zero_grad(set_to_none=True)
        rgb=batch['image'].cuda(non_blocking=True); y=truth(batch).float().cuda()
        oia=prefix(p,rgb); ref=prefix(p,img.cuda(non_blocking=True))
        target=target.cuda().float()[...,FIELDS_USED]; valid=valid.cuda()[...,FIELDS_USED]
        frozen=top(p,ref)
        spatial_loss(probes['baseline'],frozen,target,valid).backward()
        losses=[]
        for k,net in adapters.items():
            tokens=top(p,oia,net)
            pred=task(p,oia,tokens,connect=True,verify=step==1 and k=='real')
            if step==1:
                with torch.no_grad():
                    initial=task(p,oia,top(p,oia))['z']
                    check(torch.equal(initial,pred['z']),'Zero adapter changed logits')
            loss=p.mod.addon.losses(pred,y,p.net['local'].prior)[0].mean()+.2*p.mod.exchange.ranking(pred['z'],y)
            main=torch.autograd.grad(loss,tuple(net.parameters()))
            losses.append(loss.detach()); del tokens,pred,loss
            if k=='plain':
                with torch.no_grad(): ref_tokens=top(p,ref,net)
                spatial_loss(probes[k],ref_tokens,target,valid).backward()
                gradients=main
            else:
                ref_tokens=top(p,ref,net)
                if k=='displaced': spatial_loss(probes[k],ref_tokens.detach(),target,valid).backward()
                probe=probes['wrong' if k=='displaced' else k]
                seg=spatial_loss(probe,ref_tokens,target.roll(40,2) if k=='displaced' else target,valid)
                side=torch.autograd.grad(seg,tuple(net.parameters())+tuple(probe.parameters()))
                for param,g in zip(probe.parameters(),side[2:]): param.grad=g
                gradients,stat=combine(main,side[:2]); metrics[k].append(stat)
                if step==1:
                    for g in (main[1],side[1]):
                        check((g.flatten(2).norm(dim=2)>0).all(),'Missing gradient to a projection')
            for param,g in zip(net.parameters(),gradients): param.grad=g
            nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            del ref_tokens
        for head in probes.values(): nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if step==1:
            check(len(set(digest_state(m.state_dict()) for m in adapters.values()))==3,'Adapter arms did not diverge')
            check(all(q.grad is None for m in (p.backbone,p.net) for q in m.parameters()),'Frozen update')
        if step==1 or step%40==0 or step==STEPS:
            log(root,'update',step=step,n=pos,refs=len(seen),loss=torch.stack(losses).tolist(),
                real=metrics['real'][-1].tolist(),peak_mib=torch.cuda.max_memory_reserved()//2**20)
    check(step==STEPS and pos==len(order) and seen==reference_order,'Incomplete epoch')
    summary={}; vectors={}
    for k,stats in metrics.items():
        z=torch.stack(stats).cpu().numpy().astype(float)
        check(np.isfinite(z).all() and z[:,2].max()<=CAP+1.e-5 and z[:,3].min()>-1.e-5,'Projection failed')
        check((z[:,4:]>0).all(),'No gradient')
        summary[k]=dict(zip(diag,z.mean(0).tolist()),conflict=float((z[:,0]<0).mean()),tiny=float((z[:,1]<.05).mean()))
        vectors[k]=z.tolist()
    atomic(root/'projection.json',dict(keys=diag,rows=vectors,means=summary))
    check(verify_space(root,p.opt)>500,'Checkpoint reserve')
    atomic(root/'adapter.pth',dict(identity=meta['identity'],steps=step,adapters=adapters.state_dict(),probes=probes.state_dict()))
    log(root,'coverage',steps=step,n=pos,refs=len(seen),order=object_sha256(order),reference_order=object_sha256(seen),stats=summary)


@torch.no_grad()
def test_spatial(p,rows,merged,probes):
    loader,expected=batches(rows,False); seen=[]; stats={}
    weight=torch.tensor([WEIGHT[j] for j in FIELDS_USED],device='cuda')
    for rgb,y,m,idx in loader:
        seen.extend(idx.tolist()); ref=prefix(p,rgb.cuda())
        truth=y.cuda().bool()[...,FIELDS_USED]; valid=m.cuda().bool()[:,None,None,FIELDS_USED]
        for k in KEYS:
            last=top(p,ref,merged=merged.get(k))
            bits=probes[k](last.float()).reshape_as(truth)>weight.log()
            v=torch.stack([((bits&truth)&valid).sum((0,1,2)),((bits|truth)&valid).sum((0,1,2))])
            stats[k]=stats.get(k,0)+v
    check(seen==expected and len(seen)==487,'Reference validation membership')
    return {k:dict(iou=(a.double()/b.clamp_min(1)).tolist(),intersection=a.tolist(),union=b.tolist())
            for k,(a,b) in stats.items()}


@torch.no_grad()
def evaluate(root,p,adapters,probes,rows,meta):
    from fate_oia.engine.ci26_base import OrderedImages,truth,log,console
    from fate_oia.engine.ci27_replay import atomic_npz
    from fate_oia.engine.train_ci26 import check_batch_names
    merged={k:v.merge(p.backbone) for k,v in adapters.items()}
    spatial=test_spatial(p,rows,merged,probes)
    log(root,'spatial',n=len(rows),mean_iou={k:float(np.mean(v['iou'])) for k,v in spatial.items()})
    loader=OrderedImages(p.eval_ds,p.cfg,30,3,SEED+1)
    path=Path('../ci29_single_pilot01/outer.npz')
    check(sha(path)==ANCHOR,'Pilot archive drift')
    with np.load(path,allow_pickle=False) as d:
        check(p.names==d['names'].tolist() and np.array_equal(p.y,d['y']) and np.array_equal(p.tau,d['tau']),'Anchor order')
        ref=(d['z'],d['flip']);groups=d['group']
    scores={k:[] for k in KEYS};pos=0
    for batch in loader.order(p.outer):
        n=check_batch_names([batch],p.names,pos); sl=slice(pos,pos+n)
        views={k:[] for k in KEYS}; rgb=batch['image'].cuda(non_blocking=True)
        for i,img in enumerate((rgb,rgb.flip(-1))):
            ctx=prefix(p,img)
            for k in KEYS:
                tokens=top(p,ctx,merged=merged.get(k))
                if k!='baseline' and pos==0:
                    check(torch.equal(tokens,top(p,ctx,adapters[k])),'LoRA merge mismatch')
                z=task(p,ctx,tokens)['z'].cpu().numpy()
                if k=='baseline': check(np.array_equal(z,ref[i][sl]),'Frozen reference changed')
                views[k].append(z)
        for k,both in views.items(): scores[k].append(signed_readout(*both,meta['edges'],meta['prior']))
        check(np.array_equal(truth(batch).numpy(),p.y[sl]),'Truth order')
        pos+=n
        if pos%750==0 or pos==len(p.outer): log(root,'checked',n=pos)
    check(pos==len(p.outer)==3124,'Missing pilot images')
    scores={k:np.concatenate(v) for k,v in scores.items()}
    check(all(v.shape==(pos,25) and np.isfinite(v).all() for v in scores.values()),'Invalid logits')
    pred={k:sigmoid(v)>=p.tau for k,v in scores.items()}; base=pred['baseline']; y=p.y.astype(bool)
    table={k:audit.evaluate(y,pred[k],sigmoid(v),base) for k,v in scores.items()}
    for k,v in table.items():
        if k!='real': v['real_minus_control_ci']=audit.bootstrap(y,[pred[k],pred['real']],groups,4000)[0]
        console(k,np.round(v['f1'],6),np.round(v['mAP'],6),v['equal_tp'],v['corrected'],v['harmed'])
    check(abs(table['baseline']['f1'][0]-.7454267828339303)<1.e-13,'Wrong baseline')
    m=scores['baseline'][:,2:4]-logit(p.tau[2:4])
    near=pair_stats(m,y[:,2:4],groups,{k:(v-scores['baseline'])[:,2:4] for k,v in scores.items()})
    check(near['n']==3019,'Near-pair membership')
    console('near',near)
    scores_hash=atomic_npz(root/'pred.npz',names=np.array(p.names),tau=p.tau,y=y,**scores)
    bit_hash=atomic_npz(root/'edits.npz',**{k:np.packbits(v^base,axis=1) for k,v in pred.items()})
    return table,near,spatial,{'pred.npz':scores_hash,'edits.npz':bit_hash}


def run(root,source,evaluate_only):
    from fate_oia.engine.ci26_base import atomic,log,object_sha256,digest_state,seed_all
    from fate_oia.engine.train_ci26 import verify_space
    if not evaluate_only: root.mkdir(exist_ok=False)
    check(not (root/'COMPLETE.json').exists(),'Already evaluated')
    p=parent.prepare('pilot');seed_all(SEED)
    end=read(source/'COMPLETE.json'); rows=read(source/'membership.json')
    check(sha(source/'membership.json')==end['membership']==MEMBERS and list(map(len,rows))==[4446,487], 'Reference drift')
    check(sha(Path(__file__).with_name('ci32_ground.py'))==read(source/'manifest.json')['script'],'Mask logic changed')
    fit={Path(p.ds.samples[j].file_name).stem.split('_')[0] for j in p.fit}
    outer={Path(n).stem.split('_')[0] for n in p.names}
    check({r[0] for r in rows[0]}<=fit and not outer.intersection(r[0] for group in rows for r in group),'Source leak')
    adapters,probes=initialize();field=p.net['field']
    check(len(set(digest_state(m.state_dict()) for m in adapters.values()))==1,'Unmatched initial weights')
    meta=dict(parent=p.ck,public=p.public,frozen=digest_state(p.net.state_dict()),reference=MEMBERS,
              initial=digest_state(adapters.state_dict()),probe=digest_state(probes.state_dict()),
              source={q.name:sha(q) for q in sorted(Path(__file__).parent.glob('*.py'))},
              train_n=len(p.fit),outer_n=len(p.outer),seed=SEED,lr=LR,batch=30,epochs=1,steps=STEPS,
              train_sha=object_sha256(p.fit),outer_sha=object_sha256(p.outer),primary='real',
              tau=p.tau.tolist(),prior=field.prior.tolist(),edges=(field.signs*F.softplus(field.factor)).tolist(),
              mode='pilot',feature_cache=False,single_model=True,test=False,mirror=.25,rank=RANK,alpha=16.,
              channels=[FIELDS[j] for j in FIELDS_USED],blocks=list(DEPTHS),gradient_cap=CAP,
              adapter_parameters=sum(t.numel() for t in adapters['real'].parameters()))
    meta['identity']=object_sha256(meta)
    if evaluate_only:
        check(read(root/'manifest.json')==meta,'Resume drift')
    else:
        atomic(root/'manifest.json',meta)
        log(root,'start',n=len(p.fit),refs=len(rows[0]),params=meta['adapter_parameters'],free=verify_space(root,p.opt))
        train(root,p,rows[0],adapters,probes,meta)
    ck=torch.load(root/'adapter.pth',weights_only=True,map_location='cpu')
    check(ck['identity']==meta['identity'] and ck['steps']==STEPS,'Wrong adapter')
    adapters.load_state_dict(ck['adapters'],strict=True); probes.load_state_dict(ck['probes'],strict=True)
    table,near,spatial,files=evaluate(root,p,adapters.eval(),probes.eval(),rows[1],meta)
    check(digest_state(p.net.state_dict())==meta['frozen'] and digest_state(p.backbone.state_dict())==meta['public'],
          'Baseline modified')
    files.update({k:sha(root/k) for k in ('adapter.pth','projection.json')})
    atomic(root/'COMPLETE.json',dict(identity=meta['identity'],n=len(p.outer),steps=STEPS,scores=table,near=near,
                                    spatial=spatial,files=files,exact=True,merge_checked_first_batch=True))
    log(root,'complete',n=len(p.outer),primary=table['real']['f1'],proof=files['edits.npz'])


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for k in ('root','source'): ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--evaluate-only',action='store_true')
    run(**vars(ap.parse_args()))
