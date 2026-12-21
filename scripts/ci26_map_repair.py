"""Isolate instance-specific spatial supervision; never write to the live run."""
import argparse
import copy
import random
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from ci26_joint_check import guided
from ci26_support_trial import exact_spatial, fy15, predicate_map_loss, snapshot
from fate_oia.engine.ci26_base import (atomic, digest_state, file_sha256, loader, prefix, replay,
                                      remap_horizontal_flip_actions, task_state, truth)
from fate_oia.engine.ci26_deploy import deploy, metrics, NAMES, views
from fate_oia.engine.ci26_eval import paired
from fate_oia.engine.ci26_learn import reader_splits
from fate_oia.models.ci26_scene import scene,start


def swap_masks(target,mask,groups):
    # Pair by area, never by outcome. Permutation preserves each predicate's map multiset.
    area = (target>0).sum(-1).cpu().numpy()
    donor = np.broadcast_to(np.arange(len(groups))[:,None],area.shape).copy()
    for j,valid in enumerate(mask.bool().cpu().numpy().T):
        pool = sorted(np.flatnonzero(valid),key=lambda i:area[i,j])
        while len(pool)>1:
            a = pool.pop(0)
            k = next((k for k,i in enumerate(pool) if groups[i]!=groups[a]),None)
            if k is not None:
                b = pool.pop(k)
                donor[a,j],donor[b,j] = b,a
    rows = torch.as_tensor(donor,device=target.device)
    matched = rows!=torch.arange(len(groups),device=target.device)[:,None]
    return target[rows,torch.arange(target.size(1),device=target.device)],matched


def batches(ds,ids,cfg,seed,batch,builder):
    buf,names = [],[]
    for cpu in loader(ds,ids,cfg,batch,0,seed):
        names.extend(cpu['file_name'])
        buf.append(cpu)
        if len(names)==30:
            st = builder.build(names)
            own = st['predicate_map_target']
            alt,mask = swap_masks(own,st['predicate_map_mask'],[prefix(n) for n in names])
            if not mask.any():
                raise ValueError('No same-predicate different-source pairs')
            yield buf,own,alt,mask
            buf,names = [],[]
    if buf:
        raise ValueError('Unbalanced final batch')


def update(head,x,regions,t,mask,method):
    saved = []
    def capture(z,dim):
        saved.append(z)
        return exact_spatial(z,dim)
    head.spatial_distribution = capture
    try:
        with torch.autocast('cuda',dtype=torch.bfloat16):
            p = head(x,regions)['predicate_attention']
    finally:
        head.spatial_distribution = exact_spatial
    z, = saved
    if method=='legacy':
        return predicate_map_loss(p,t,mask)
    return fy15(z,p,t,mask)


def adapt(net,feed,lr):
    heads,opts,params = {},{},{}
    for key in ('legacy','fy','wrong'):
        head = copy.deepcopy(net.foundation.predicate_head)
        head.query_proj.requires_grad_(True)
        head.key_proj.requires_grad_(True)
        heads[key] = head
        params[key] = [w for w in head.parameters() if w.requires_grad]
        opts[key] = torch.optim.AdamW(params[key],lr=lr,weight_decay=0.)
    names,trace = [],[]
    for batch,own,alt,mask in feed:
        for opt in opts.values():
            opt.zero_grad(set_to_none=True)
        row = dict(paired=int(mask.sum()))
        lo = 0
        for cpu in batch:
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                x = net.encode_images(cpu['image'].cuda())['patch_tokens_by_layer'].clone()
                first,_,regions,_ = net.foundation.ego(x[:,0])
                x[:,0] = first
            names.extend(cpu['file_name'])
            hi = lo+len(x)
            valid = mask[lo:hi].cuda().float()
            for key,head in heads.items():
                t = (alt if key=='wrong' else own)[lo:hi].cuda()
                loss = update(head,x,regions,t,valid,key)*valid.sum()/row['paired']
                loss.backward()
                row[key] = row.get(key,0.)+float(loss.detach())
            lo = hi
            del x,first,regions,t,loss
        for key,opt in opts.items():
            norm = torch.nn.utils.clip_grad_norm_(params[key],.25,error_if_nonfinite=True)
            row[key+'_norm'] = float(norm)
            opt.step()
        trace.append(row)
        if not len(names)%300:
            print('FIT',len(names),row,torch.cuda.max_memory_reserved()//2**20,flush=True)
    return {k:v.requires_grad_(False) for k,v in heads.items()},trace,names


def grounding(p,t,a,mask):
    peak = p.argmax(-1,keepdim=True)
    def overlap(target):
        fg = target>0
        hit = fg.gather(-1,peak).squeeze(-1)
        missed = ~((p>0)&fg).any(-1)
        left = ((p==0)*target).sum(-1)/target.sum(-1).clamp_min(1.e-8)
        return torch.stack([(fg*p).sum(-1),hit,missed,left],-1)
    own,other = overlap(t),overlap(a)
    return (torch.cat((own,other,mask[...,None]),-1)*mask[...,None]).double().sum(0).cpu().numpy()


@torch.no_grad()
def compare(net,heads,dep,feed,seed):
    original = net.foundation.predicate_head
    arms = dict(fixed=original,**heads)
    stats = {k:np.zeros((32,9)) for k in arms}
    preds,probs,sites,coverage = ({k:[] for k in arms} for _ in range(4))
    names,labels = [],[]
    policy = net.foundation.trunk.acquisition
    try:
        for batch,own,alt,mask in feed:
            lo = 0
            for cpu in batch:
                image = cpu['image'].cuda()
                hi = lo+len(image)
                gt,sham,valid = [v[lo:hi].cuda() for v in (own,alt,mask)]
                if not names:
                    ref = views(net,dict(image=image),dep,False)[0]
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    raw,flipraw = net.encode_images(image),net.encode_images(image.flip(-1))
                for key,head in arms.items():
                    net.foundation.predicate_head = head
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        other = net.decode_from_field(flipraw,action_scale=1.,reason_scale=.6)
                        flip = remap_horizontal_flip_actions(other['action_logits_final']).float()
                        del other
                        net.action_evidence.ci26_trace = True
                        out = net.decode_from_field(raw,action_scale=1.,reason_scale=.6)
                        net.action_evidence.ci26_trace = False
                        z = torch.cat((out['action_logits_final'],out['reason_logits_final']),1).float()
                    p = deploy(z,flip,dep)
                    if not names and key=='fixed':
                        torch.testing.assert_close(p,ref,rtol=0,atol=0)
                    state = scene(out,p,dep['tau'],z,flip)
                    ask = guided(policy,state,start(state),0)
                    stats[key] += grounding(out['predicate_attention'],gt,sham,valid)
                    coverage[key].append((out['name_id']>=0).cpu().numpy())
                    preds[key].append((p>=dep['tau']).cpu().numpy())
                    sites[key].append(ask['sites'].cpu().numpy())
                    probs[key].append(p.cpu().numpy())
                    del out,state,ask
                net.foundation.predicate_head = original
                names.extend(cpu['file_name'])
                labels.append(truth(cpu).bool().numpy())
                lo = hi
                del raw,flipraw
            if not len(names)%150:
                print('HOLD',len(names),torch.cuda.max_memory_reserved()//2**20,flush=True)
    finally:
        net.foundation.predicate_head = original
        net.action_evidence.ci26_trace = False
    labels = np.concatenate(labels)
    for table in (preds,probs,sites,coverage):
        for k in table:
            table[k] = np.concatenate(table[k])
    def describe(x):
        keys = ['mass','peak','miss','outside','donor_mass','donor_peak','donor_miss','donor_outside']
        return dict(count=int(x[-1]),**dict(zip(keys,(x[:-1]/max(x[-1],1)).tolist())))
    summary = {}
    for key in arms:
        scores = metrics(labels,preds[key])
        row = {k:scores[k] for k in NAMES}
        row.update(ground=describe(stats[key].sum(0)),named=float(coverage[key].mean()),
                   predicates={n:describe(x) for n,x in zip(original.names,stats[key])})
        for name,sl in [('act',slice(4)),('exp',slice(4,None))]:
            change = (preds[key]!=preds['fixed'])[:,sl]
            row[name] = dict(address=float((sites[key]!=sites['fixed'])[:,sl].any(-1).mean()),
                             mean_abs=float(np.abs(probs[key]-probs['fixed'])[:,sl].mean()),
                             fixes=int((change&(preds[key]==labels)[:,sl]).sum()),
                             harms=int((change&(preds[key]!=labels)[:,sl]).sum()))
        summary[key] = row
        print(key,*[round(row[k],6) for k in NAMES],row['ground'],row['act'],row['exp'],flush=True)
    with threadpool_limits(limits=1):
        intervals = paired(labels,dict(live=preds['fy'],**{k:v for k,v in preds.items() if k!='fy'}),
                           [prefix(n) for n in names],2000,seed)
    return summary,intervals,names


def run(root,dest,tag,train,hold,batch):
    if (dest.exists() or root.resolve() in dest.resolve().parents or min(train,hold,batch)<1
            or train%30 or hold%30 or 30%batch):
        raise ValueError('Fresh diagnostic output and full batches required')
    m,sha,cfg,ds,splits,net,dep = snapshot(root,tag)
    seed = m['seed']
    before = digest_state(task_state(net))
    builder = replay.AIEStructuredEvidenceBuilder(cfg['primary']['scene_predicates'],cfg['data']['bdd100k_root'])
    if builder.names!=net.foundation.predicate_head.names:
        raise ValueError('Predicate order changed')
    roles = reader_splits(ds,splits,m['config']['repair'])
    rng = random.Random(seed+1193)
    fit,valid = rng.sample(roles['proposal'],train),rng.sample(roles['route'],hold)
    lr = cfg['training']['lr_primary']
    def feed(ids):
        return batches(ds,ids,cfg,seed,batch,builder)
    heads,trace,names = adapt(net,feed(fit),lr)
    result,intervals,testing = compare(net,heads,dep,feed(valid),seed)
    for ids,loaded in ((fit,names),(valid,testing)):
        if loaded!=[ds.samples[i].file_name for i in ids]:
            raise ValueError('Input order changed')
    if before!=digest_state(task_state(net)) or set(map(prefix,names))&set(map(prefix,testing)):
        raise ValueError('Original weight changed or source collision')
    deps = [Path(__file__),*(Path(__file__).with_name('ci26_'+k+'.py') for k in ('support_trial','transport','joint_check'))]
    atomic(dest,dict(base=sha,tag=tag,identity=m['identity'],calibration=dep['hash'],train=names,hold=testing,
                     trace=trace,lr=lr,batch=batch,inputs={p.name:file_sha256(p) for p in deps},
                     result=result,fy_intervals=intervals,scope='Original train RGB. Only Q/K projection '
                     'adaptation. Matched labeled positives only, donor from another source of same predicate. '
                     'Frozen main model saw all rows; no test, no cut fitting, no free dynamic decisions.'))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('tag')
    for k,n in (('train',1500),('hold',1500),('batch',3)):
        p.add_argument('--'+k,type=int,default=n)
    run(**vars(p.parse_args()))
