"""Paired writer-only RGB experiment: score shortcut versus loss of the common layer mode."""
import argparse
import copy
import hashlib
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from threadpoolctl import threadpool_limits

from ci26_calibration_cross import locked_pairs, stats
from ci26_joint_check import guided, moved, observe
from ci26_transport import snapshot
from fate_oia.engine.ci26_base import atomic, digest_state, file_sha256, loader, prefix, truth
from fate_oia.engine.ci26_deploy import metrics, views, NAMES
from fate_oia.engine.ci26_eval import paired
from fate_oia.engine.ci26_learn import balanced, reader_splits
from fate_oia.models.ci26_policy import margin, start


def conditional_rank(delta,y,m,source):
    # Positive and negative must be on the same original decision side. Intercepts cancel.
    gap = m[:,None]-m[None,:]
    same = (m[:,None]>=0)==(m[None,:]>=0)
    use = (y[:,None]>y[None,:]) & same & (gap.abs()<=.7) & (source[:,None]!=source[None,:])[...,None]
    weight = use*torch.exp(-gap.abs()/.35-.5*(m[:,None].abs()+m[None,:].abs()))
    loss = balanced(F.softplus(-gap-delta[:,None]+delta[None,:]),weight)
    return loss,torch.stack((use[...,:4].sum(),use[...,4:].sum()))


def dc_modes(field,sites,offsets):
    # Same two poles x three layers x five points as SceneReader.purchase. No new sites.
    idx = sites[...,None]+offsets
    rows = torch.arange(len(sites),device=sites.device)[:,None,None,None,None]
    layers = torch.arange(3,device=sites.device)[None,None,None,:,None]
    values = field[rows,layers,idx[:,:,:,None,:]].float()
    polar = values.mean((-2,-3))
    a,b = F.layer_norm(polar,(polar.size(-1),)).unbind(2)
    return torch.cat((a+b,a-b),-1)*.5


class WriterTrial(nn.Module):
    def __init__(self,original):
        super().__init__()
        self.writer = copy.deepcopy(original)
        del self.writer.nominate
        self.writer.requires_grad_(True)
        nn.init.zeros_(self.writer.write.weight)
        # All four cells start identically. A masked input changes no computation in the control.
        for name in ('content','amplitude'):
            layer = getattr(self.writer,name)
            widened = nn.Linear(layer.in_features+768,layer.out_features,bias=False,device=layer.weight.device)
            with torch.no_grad():
                widened.weight.zero_()
                widened.weight[:,:layer.in_features].copy_(layer.weight)
            setattr(self.writer,name,widened)

    def forward(self,x,dc,sham=False):
        prefix = 'other_' if sham else ''
        e,v = x[prefix+'e'],x[prefix+'dc']
        d,_ = self.writer(torch.cat((e,v if dc else torch.zeros_like(v)),-1),x)
        return d.diagonal(dim1=1,dim2=2).masked_fill(x['locked'],0.)


@torch.no_grad()
def extract(net,dep,cpu,check):
    pol = net.foundation.trunk.acquisition
    s = views(net,dict(image=cpu['image'].cuda()),dep,True)
    st = start(s)
    ins = guided(pol,s,st,0)
    if not ins['legal'].all() or ins['op'].any():
        raise ValueError('Invalid fixed questions')
    rec = observe(pol,s,st,0,ins)
    x = {k:ins[k] for k in ('permission','query','interaction')}
    x.update(e=rec['e'],dc=dc_modes(s['detail'],ins['sites'],pol.reader.offset),
             z=st['z'],p=st['p'],m=margin(s,st),locked=(st['p']<=0)|(st['p']>=1),
             live=rec['proposal'].diagonal(dim1=1,dim2=2))
    if check:
        alt = moved(pol,s,st,ins)
        control = observe(pol,s,st,0,alt)
        other = observe(pol,s,st,0,ins,control['values'])
        x.update(other_e=other['e'],other_dc=dc_modes(s['detail'],alt['sites'],pol.reader.offset),
                 live_sham=other['proposal'].diagonal(dim1=1,dim2=2))
    return x


def batches(net,dep,ds,ids,cfg,batch,seed,check):
    # Never persist per-image features. Release all measured vectors after the optimizer step.
    names,parts,labels = [],[],[]
    seen = 0
    for cpu in loader(ds,ids,cfg,batch,0,seed):
        parts.append(extract(net,dep,cpu,check))
        labels.append(truth(cpu).cuda())
        names.extend(cpu['file_name'])
        if len(names)>=30 or seen+len(names)==len(ids):
            if names!=[ds.samples[i].file_name for i in ids[seen:seen+len(names)]]:
                raise RuntimeError('Image order drift')
            seen += len(names)
            yield {k:torch.cat([x[k] for x in parts]) for k in parts[0]},torch.cat(labels),names
            names,parts,labels = [],[],[]
            if seen%300==0 or seen==len(ids):
                print('HOLD' if check else 'FIT',seen,len(ids),torch.cuda.max_memory_reserved()//2**20,flush=True)
    if seen!=len(ids):
        raise ValueError('Incomplete coverage')


def fit(heads,stream,lr):
    totals = {k:[] for k in heads}
    opt = torch.optim.AdamW(heads.parameters(),lr=lr,weight_decay=.01)
    pairs = torch.zeros(2,device='cuda',dtype=torch.long)
    for x,y,names in stream:
        opt.zero_grad(set_to_none=True)
        src = np.unique([prefix(n) for n in names],return_inverse=True)[1]
        src = torch.tensor(src,device=y.device)
        for key,head in heads.items():
            d = head(x,key.endswith('_dc'))
            if not totals[key] and d.count_nonzero():
                raise ValueError('Nonzero initial shift')
            if key.startswith('pair'):
                rank,counts = conditional_rank(d,y,x['m'],src)
                if key=='pair':
                    pairs += counts
                loss = rank+.1*balanced(d.square(),~x['locked'])
            else:
                point = F.binary_cross_entropy_with_logits(x['z']+d,y,reduction='none')
                loss = balanced(point,(.25+torch.exp(-x['m'].abs()))*~x['locked'])
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
            totals[key].append((float(loss.detach()),float(norm)))
        opt.step()
    if not (pairs>0).all() or any(not any(n>0 for _,n in row) for row in totals.values()):
        raise AssertionError('Missing learning signal')
    return dict(pairs=pairs.tolist(),steps=len(totals['point']),loss_grad=totals)


@torch.no_grad()
def assess(heads,stream,tau,seed):
    rows,labels,names = [],[],[]
    for x,y,ids in stream:
        d = {k:x[k] for k in ('z','p','live','live_sham')}
        for name,head in heads.items():
            d[name] = head(x,name.endswith('_dc'))
            d[name+'_sham'] = head(x,name.endswith('_dc'),True)
        rows.append({k:v.double().cpu().numpy() for k,v in d.items()})
        labels.append(y.bool().cpu().numpy())
        names.extend(ids)
    data = {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    p,z,y = data.pop('p'),data.pop('z'),np.concatenate(labels)
    data['no_read'] = z*0
    groups = np.asarray([prefix(s) for s in names])
    f = np.asarray([hashlib.sha256(s.encode()).digest()[0]%2==0 for s in groups])
    tasks = [('act',slice(4)),('exp',slice(4,None))]
    cut = np.log(tau/(1-tau))
    pairs = {k:locked_pairs((z-cut)[:,sl],groups,f) for k,sl in tasks}
    results,preds = {},{}
    for key,d in data.items():
        b = np.where(d==0,p>=tau,z+d>=cut)
        preds[key] = b
        scores = metrics(y,b)
        results[key] = {k:scores[k] for k in NAMES}
        for k,sl in tasks:
            results[key][k] = stats(y[:,sl],z[:,sl],p[:,sl],tau[sl],d[:,sl],pairs[k])
        print(key,*[round(scores[k],6) for k in NAMES],*[results[key][k]['pair']['win'] for k,sl in tasks],flush=True)
    controls = ('no_read','live','point','pair','point_dc','pair_dc_sham')
    with threadpool_limits(limits=1):
        checks = paired(y,dict(live=preds['pair_dc'],**{'vs_'+k:preds[k] for k in controls}),groups,2000,seed)
    return results,checks,names


def run(root,dest,tag,train,hold,batch):
    if dest.exists() or root.resolve() in dest.resolve().parents or min(train,hold,batch)<1 or 30%batch:
        raise ValueError('Need fresh destination and microbatch dividing 30')
    m,sha,cfg,ds,splits,net,dep = snapshot(root,tag)
    opt,seed = m['config'],m['seed']
    roles = reader_splits(ds,splits,opt['repair'])
    rng = random.Random(seed+481)
    learn = rng.sample(roles['proposal'],train)
    check = rng.sample(roles['route'],hold)
    def groups(idx):
        return {prefix(ds.samples[i].file_name) for i in idx}
    if groups(learn)&groups(check) or (groups(learn)|groups(check))&groups(roles['C']):
        raise ValueError('Role contamination')
    first = WriterTrial(net.foundation.trunk.acquisition.steps[0].proposal)
    initial = digest_state(first.state_dict())
    heads = nn.ModuleDict({k:copy.deepcopy(first) for k in ('point','point_dc','pair','pair_dc')})
    before = digest_state(net.foundation.trunk.acquisition.state_dict())
    summary = fit(heads,batches(net,dep,ds,learn,cfg,batch,seed,False),opt['head_lr'])
    results,checks,names = assess(heads.eval(),batches(net,dep,ds,check,cfg,batch,seed,True),
                                 dep['tau'].cpu().numpy(),seed)
    if before!=digest_state(net.foundation.trunk.acquisition.state_dict()):
        raise ValueError('Changed original reader')
    deps = ['ci26_sidefit','ci26_transport','ci26_calibration_cross','ci26_joint_check']
    atomic(dest,dict(identity=m['identity'],base=sha,tag=tag,initial=initial,lr=opt['head_lr'],micro=batch,
                     files={k:file_sha256(Path(__file__).with_name(k+'.py')) for k in deps},
                     heads={k:digest_state(h.state_dict()) for k,h in heads.items()},
                     train=[ds.samples[i].file_name for i in learn],hold=names,fit=summary,result=results,
                     pair_dc_intervals=checks,scope='Writer-only training ablation, main model saw all train. '
                     '25 fixed guided questions. No authorized decisions, no test, no checkpoint exports. '
                     'All four cells reset final projection and fit in deployed coordinates. Pair cells use '
                     'conditional ranking plus size penalty; DC accesses the same purchased coordinates.'))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('tag')
    p.add_argument('--train',type=int,default=3000)
    p.add_argument('--hold',type=int,default=1500)
    p.add_argument('--batch',type=int,default=6)
    run(**vars(p.parse_args()))
