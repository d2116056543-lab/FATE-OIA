"""Train-only matched-pole trial. All comparisons hold question and paid area fixed."""
import argparse
import hashlib
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from threadpoolctl import threadpool_limits

from ci26_calibration_cross import locked_pairs, stats
from ci26_joint_check import guided
from ci26_sidefit import conditional_rank
from ci26_transport import snapshot
from fate_oia.engine.ci26_base import atomic, file_sha256, loader, prefix, truth
from fate_oia.engine.ci26_deploy import views, metrics, NAMES
from fate_oia.engine.ci26_eval import paired
from fate_oia.engine.ci26_learn import balanced, reader_splits
from fate_oia.models.ci26_policy import start, margin


def matched(centers, sites, middle, salts, extra=False):
    # Reduced random keys are seeded by filename so batch order cannot change the controls.
    ids = torch.arange(144,device=sites.device)
    band = lambda z: (z//16)*3+(z%16)*3//16
    mask = (band(ids)==band(centers)[...,None]) & ~(ids==centers[...,None]).any(-2,keepdim=True)
    q = torch.arange(centers.size(1),device=sites.device)[None,:,None]
    key = ((salts[:,None,None]+q*271+ids*9973)%2147483647*48271)%2147483647
    key = ((key^(key>>11))*104729)%2147483647
    def pick(legal):
        plus = key.masked_fill(~legal[:,:,0],-1).argmax(-1)
        minus = key.masked_fill(~legal[:,:,1] | (ids==plus[...,None]),-1).argmax(-1)
        result = torch.stack((plus,minus),-1)
        if not legal.gather(-1,result[...,None]).all() or (plus==minus).any():
            raise AssertionError('Duplicate control site')
        return result
    first = pick(mask)
    shift = sites-middle[centers]
    if not extra:
        return first,middle[first]+shift
    # Only one additional same-band site per pole is needed for a two-site placebo.
    alt = key[:,:,None].expand_as(mask).masked_fill(~mask | (ids==first[...,None]),-1).argmax(-1)
    if (alt==first).any() or not mask.gather(-1,alt[...,None]).all():
        raise AssertionError('Degenerate placebo')
    return middle[first]+shift,middle[alt]+shift


def contrasts(x):
    v = x[:,:,0]-x[:,:,1]
    return F.layer_norm(v,(v.size(-1),)).flatten(2)


def two_reads(m):
    # A sparse evaluation mask, not a speed benchmark or a trained controller.
    def ask(a):
        return F.one_hot(a.abs().argmin(1),a.size(1)).bool() & (a.abs()<=1.5)
    return torch.cat((ask(m[:,:4]),ask(m[:,4:])),1)


@torch.no_grad()
def extract(net,dep,cpu,hold):
    pol = net.foundation.trunk.acquisition
    s = views(net,dict(image=cpu['image'].cuda()),dep,True)
    st = start(s)
    ins = guided(pol,s,st,0)
    idx = torch.tensor([int(hashlib.sha256(v.encode()).hexdigest()[:7],16) for v in cpu['file_name']],device='cuda')
    first,second = matched(ins['centers'],ins['sites'],pol.reader.center,idx,True)
    def read(sites):
        rows = torch.arange(len(sites),device='cuda')[:,None,None,None,None]
        layers = torch.arange(3,device='cuda')[None,None,None,:,None]
        pos = sites[:,:,:,None,None]+pol.reader.offset
        return s['detail'][rows,layers,pos].float().mean(-2)
    a,b = read(ins['sites']),read(first)
    pair = lambda u,v: torch.stack((u,v),2)
    x = dict(primary=a,positive=pair(a[:,:,0],b[:,:,0]),negative=pair(a[:,:,1],b[:,:,1]),
             p=st['p'],z=st['z'],m=margin(s,st),y=truth(cpu).cuda())
    if hold:
        c = read(second)
        x.update(sham=b,swap_plus=pair(b[:,:,0],a[:,:,1]),swap_minus=pair(a[:,:,0],b[:,:,1]),
                 positive_sham=pair(c[:,:,0],b[:,:,0]),negative_sham=pair(c[:,:,1],b[:,:,1]))
    return x


def stream(net,dep,ds,ids,cfg,seed,batch,hold):
    rows,names,seen = [],[],0
    for cpu in loader(ds,ids,cfg,batch,0,seed):
        rows.append(extract(net,dep,cpu,hold))
        names.extend(cpu['file_name'])
        if len(names)==30:
            if names != [ds.samples[i].file_name for i in ids[seen:seen+30]]:
                raise ValueError('Unexpected order')
            seen += 30
            yield {k:torch.cat([r[k] for r in rows]) for k in rows[0]},names
            if seen%300==0 or seen==len(ids):
                print('EVAL' if hold else 'FIT',seen,len(ids),torch.cuda.max_memory_reserved()//2**20,flush=True)
            rows,names = [],[]
    if seen!=len(ids):
        raise ValueError('Incomplete trial')


def feature(x,mode):
    if mode=='sum':
        return F.layer_norm(x.mean(2),(x.size(-1),)).flatten(2)
    return contrasts(x)


def shift(w,t,mode):
    # Zero bias. For contrast arms reversing the two observations reverses the signed edit.
    return 1.5*torch.tanh((feature(t,mode)*w).sum(-1)/1.5)


def run(root,dest,tag,train,hold,batch):
    if (dest.exists() or root.resolve() in dest.resolve().parents or min(train,hold,batch)<1 or
            train%30 or hold%30 or 30%batch):
        raise ValueError('Fresh destination and complete effective batches required')
    m,sha,cfg,ds,splits,net,dep = snapshot(root,tag)
    seed = m['seed']
    roles = reader_splits(ds,splits,m['config']['repair'])
    rng = random.Random(seed+481)
    learn,check = rng.sample(roles['proposal'],train),rng.sample(roles['route'],hold)
    def sources(ids):
        return {prefix(ds.samples[i].file_name) for i in ids}
    if sources(learn)&sources(check) or (sources(learn)|sources(check))&sources(roles['C']):
        raise ValueError('Source leakage')
    modes = dict(sum='primary',contrast='primary',positive='positive',negative='negative')
    # Each arm gets 25 x 1152 readout weights; all-zero proposals at initialization.
    ws = nn.ParameterDict({k:nn.Parameter(torch.zeros(25,1152,device='cuda')) for k in modes})
    opt = torch.optim.AdamW(ws.parameters(),lr=m['config']['head_lr'],weight_decay=.01)
    trace = []
    for x,names in stream(net,dep,ds,learn,cfg,seed,batch,False):
        opt.zero_grad(set_to_none=True)
        src = torch.tensor(np.unique([prefix(n) for n in names],return_inverse=True)[1],device='cuda')
        losses = {}
        for k,site in modes.items():
            d = shift(ws[k],x[site],k)
            rank,counts = conditional_rank(d,x['y'],x['m'],src)
            loss = rank+.1*balanced(d.square(),torch.ones_like(d))
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_([ws[k]],1.,error_if_nonfinite=True)
            losses[k] = [loss.item(),float(grad)]
        trace.append(losses)
        opt.step()
    if any(not ws[k].count_nonzero() for k in modes):
        raise ValueError('Inert readout')
    rows,names = [],[]
    with torch.no_grad():
        for x,ids in stream(net,dep,ds,check,cfg,seed,batch,True):
            d = {k:x[k] for k in ('p','z','m','y')}
            d['ask'] = two_reads(x['m'])
            for k,site in modes.items():
                d[k] = shift(ws[k],x[site],k)
                if site=='primary':
                    for alt in ('sham','swap_plus','swap_minus'):
                        d[k+'_'+alt] = shift(ws[k],x[alt],k)
                else:
                    d[k+'_sham'] = shift(ws[k],x[site+'_sham'],k)
                if k!='sum':
                    torch.testing.assert_close(shift(ws[k],x[site].flip(2),k),-d[k])
            rows.append({k:v.double().cpu().numpy() for k,v in d.items()})
            names.extend(ids)
    data = {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    p,z,y,dist,ask = (data.pop(k) for k in ('p','z','y','m','ask'))
    tau = dep['tau'].cpu().numpy()
    cut = np.log(tau/(1-tau))
    y = y.astype(bool)
    data['no_read'] = z*0
    groups = np.asarray([prefix(v) for v in names])
    folds = np.asarray([int(hashlib.sha256(s.encode()).hexdigest()[:2],16)%2==0 for s in groups])
    tasks = [('act',slice(4)),('exp',slice(4,None))]
    pairs = {k:locked_pairs((z-cut)[:,sl],groups,folds) for k,sl in tasks}
    summary = {}
    for condition,mask in [('all',np.ones_like(ask)),('budget',ask)]:
        res,preds = {},{}
        for key,value in data.items():
            d = value*mask*(p>0)*(p<1)
            b = np.where(d==0,p>=tau,z+d>=cut)
            preds[key] = b
            score = metrics(y,b)
            res[key] = {k:score[k] for k in NAMES}
            for k,sl in tasks:
                res[key][k] = stats(y[:,sl],z[:,sl],p[:,sl],tau[sl],d[:,sl],pairs[k])
            print(condition,key,*[round(score[k],6) for k in NAMES],flush=True)
        with threadpool_limits(limits=1):
            intervals = {k:paired(y,dict(live=preds[k],sham=preds[k+'_sham'],no_read=preds['no_read']),
                                  groups,2000,seed) for k in modes}
        summary[condition] = dict(result=res,intervals=intervals,reads=int(mask.sum()))
    deps = [Path(__file__),*(Path(__file__).with_name('ci26_'+k+'.py') for k in
            ('calibration_cross','joint_check','transport','sidefit'))]
    atomic(dest,dict(base=sha,tag=tag,identity=m['identity'],calibration=dep['hash'],
                     inputs={p.name:file_sha256(p) for p in deps},train=[ds.samples[i].file_name for i in learn],
                     hold=names,batch=batch,loss_grad=trace,summary=summary,
                     scope='Training-side trial; primary saw these rows. Each question buys two 5-point '
                           'crosses at three depths, not two decisions. Budget mask computed from pre-read '
                           'margin only, at most one question per task. Dense replay, not deployed latency. '
                           'Intervals per arm exploratory. No test, learned routing, or authorization.'))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('tag')
    p.add_argument('--train',type=int,default=3000)
    p.add_argument('--hold',type=int,default=1500)
    p.add_argument('--batch',type=int,default=6)
    run(**vars(p.parse_args()))
