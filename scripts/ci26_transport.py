"""Intervene on signed measurements and transport each action through its frozen decoder."""
import argparse
import hashlib
import io
import json
import random
from pathlib import Path

import numpy as np
import torch

from ci26_calibration_cross import locked_pairs, other_fold_means, stats
from ci26_joint_check import guided, moved, observe
from fate_oia.engine.ci26_base import (atomic, file_sha256, loader, make_base, object_sha256,
                                      prefix, restore_task, seed_all, truth)
from fate_oia.engine.ci26_bench import setup
from fate_oia.engine.ci26_deploy import deploy, device_copy, metrics, views
from fate_oia.models.ci26_policy import innovation, start
from fate_oia.models.ci26_repair import valid_channels


def transport(s, dep, delta):
    # Only the focal action is edited. Joint calibration also moves other marginals;
    # do not give the primary action permission to overwrite those other outputs.
    original = s['original']
    n = len(original)
    a = original[:,None,:].expand(-1,4,-1).clone()
    a[:,:,:4] += torch.diag_embed(delta[:,:4])
    flip = s['flip'][:,None,:].expand(-1,4,-1).reshape(-1,4)
    edited = deploy(a.flatten(0,1),flip,dep).reshape(n,4,-1).diagonal(dim1=1,dim2=2)
    baseline = s['p0'][:,:4]
    def logit(p):
        return torch.logit(p.double().clamp(1.e-12,1-1.e-12))
    change = logit(edited)-logit(baseline)
    keep = (delta[:,:4]==0) | (baseline<=0) | (baseline>=1)
    return torch.cat((change.masked_fill(keep,0).to(delta),delta[:,4:]),-1)


def split_write(writer, actual, predicted):
    # Swapping measured poles preserves RMS, the query, forecast, uncertainty and gate inputs
    # upstream of the signed residual. The writer itself is reevaluated in both cases.
    live = writer(actual-predicted)
    reversed_read = writer(-actual-predicted)
    return dict(live=live, reversed_read=reversed_read, odd=.5*(live-reversed_read),
                even=.5*(live+reversed_read), positive_only=writer(actual),
                predicted_only=writer(-predicted))


def arms(policy,s,dep):
    st = start(s)
    ins = guided(policy,s,st,0)
    alt = moved(policy,s,st,ins)
    obs = observe(policy,s,st,0,ins)
    wrong = observe(policy,s,st,0,alt)
    displaced = observe(policy,s,st,0,ins,wrong['values'])
    def diag(x):
        return x.diagonal(dim1=1,dim2=2)
    def decompose(rec):
        values,mu,sigma = (rec[k] for k in ('values','mu','sigma'))
        mask = valid_channels(ins['op'],sigma.shape[-1])
        c = innovation(values,mu,sigma,'unconditional',mask)
        mu_gap = ((mu[:,:,0]-mu[:,:,1])/sigma).masked_fill(~mask,0)
        power = c.square().sum(-1,keepdim=True)/mask.sum(-1,keepdim=True)
        rms = power.clamp_min(1.e-20).sqrt().masked_fill(power==0,0)
        def writer(residual):
            e = residual*rms/(rms+policy.repair['anchor_floor'])
            return diag(policy.steps[0].proposal(e,ins)[0]).masked_fill((s['p0']<=0)|(s['p0']>=1),0)
        rows = split_write(writer,c,mu_gap)
        torch.testing.assert_close(rows['live'],diag(rec['proposal']),atol=0,rtol=0)
        rev = observe(policy,s,st,0,ins,values.flip(2))
        torch.testing.assert_close(rows['reversed_read'],diag(rev['proposal']),atol=0,rtol=0)
        return rows
    rows = decompose(obs)
    other = decompose(displaced)
    rows['live'] = diag(obs['proposal'])
    rows['sham'] = diag(displaced['proposal'])
    rows['sham_odd'] = other['odd']
    rows['transport'] = transport(s,dep,rows['live'])
    rows['transport_sham'] = transport(s,dep,rows['sham'])
    rows['transport_odd'] = transport(s,dep,rows['odd'])
    rows['transport_sham_odd'] = transport(s,dep,rows['sham_odd'])
    rows.update(p=st['p'],z=st['z'],tau=s['tau'].expand_as(st['p']))
    return {k:v.detach().double().cpu().numpy() for k,v in rows.items()}


def report(table,y,names):
    z,p,tau = [table.pop(k) for k in ('z','p','tau')]
    cut = np.log(tau/(1-tau))
    base = p>=tau
    g = np.asarray([prefix(v) for v in names])
    fold = np.asarray([hashlib.sha256(s.encode()).digest()[0]%2==0 for s in g])
    table['no_read'] = np.zeros_like(z)
    table['class_only'] = other_fold_means(table['live'],fold)
    table['transport_class_only'] = other_fold_means(table['transport'],fold)
    groups = [('act',slice(4)),('exp',slice(4,None))]
    pairs = {k:locked_pairs((z-cut)[:,sl],g,fold) for k,sl in groups}
    rows = {}
    for name,d in table.items():
        if d.shape!=y.shape or not np.isfinite(d).all():
            raise ValueError('Bad shifts: '+name)
        b = np.where(d==0,base,z+d>=cut)
        m = metrics(y,b)
        r = {k:m[k] for k in ('Act_mF1','Act_oF1','Exp_mF1','Exp_oF1')}
        for key,sl in groups:
            r[key] = stats(y[:,sl],z[:,sl],p[:,sl],tau[:,sl],d[:,sl],pairs[key])
        rows[name] = r
    for k,sl in groups:
        if rows['class_only'][k]['pair']['win'] not in (.5,None):
            raise AssertionError('Common shift changed matched ordering')
        print(k, 'gain, F1 macro, overall, signed win, mean magnitude',flush=True)
        for name,r in rows.items():
            x = r[k]
            print(name,*[round(v,6) if v is not None else None for v in (
                x['gain'],r[k.title()+'_mF1'],r[k.title()+'_oF1'],x['pair']['win'],x['mean_abs'])])
    return rows


def snapshot(root,tag):
    m = json.loads((root/'manifest.json').read_bytes())
    if m['smoke'] or not m['config'].get('joint_evidence') or m['task_init']!='random' or m['training_count']!=16082:
        raise ValueError('Expected joint primary on all RGB training images')
    raw = (root/'best_base.pth').read_bytes()
    ck = torch.load(io.BytesIO(raw),map_location='cpu',weights_only=False)
    if ck['score']['tag']!=tag or ck['identity']!=m['identity']:
        raise ValueError('Changed checkpoint')
    seed_all(m['seed'])
    cfg,ds,_,splits,split = setup(m['config'])
    if object_sha256(split)!=m['split_sha']:
        raise ValueError('Changed data')
    net = make_base(cfg,m['config'])
    restore_task(net,ck['model'])
    net.eval().requires_grad_(False)
    return m,hashlib.sha256(raw).hexdigest(),cfg,ds,splits,net,device_copy(ck['dep'])


@torch.no_grad()
def run(root,dest,tag,count,batch):
    if dest.exists() or root.resolve() in dest.resolve().parents or not 2<=count<=16082:
        raise ValueError('Choose a fresh diagnostic path')
    m,sha,cfg,ds,splits,net,dep = snapshot(root,tag)
    ids = random.Random(m['seed']).sample(splits['B'],count)
    outputs,labels,names = [],[],[]
    for cpu in loader(ds,ids,cfg,batch,0,m['seed']):
        s = views(net,dict(image=cpu['image'].cuda()),dep,True)
        outputs.append(arms(net.foundation.trunk.acquisition,s,dep))
        labels.append(truth(cpu).bool().numpy())
        names.extend(cpu['file_name'])
        del s
        if len(names)%192==0 or len(names)==count:
            print('TRANSPORT',len(names),count,torch.cuda.max_memory_reserved()//2**20,flush=True)
    if names!=[ds.samples[i].file_name for i in ids] or len(set(names))!=count:
        raise ValueError('Row drift')
    table = {k:np.concatenate([r[k] for r in outputs]) for k in outputs[0]}
    result = report(table,np.concatenate(labels),names)
    deps = [Path(__file__),*(Path(__file__).with_name('ci26_'+k+'.py') for k in ('joint_check','calibration_cross'))]
    atomic(dest,dict(tag=tag,identity=m['identity'],base=sha,names=names,files={p.name:file_sha256(p) for p in deps},
                     result=result,scope='Training data seen by primary, 25 fixed guided focal proposals, no approval. '
                     'Even includes forecast and interactions with magnitude, not necessarily a constant. '
                     'Predicted-only holds observed RMS. No-read is calibrated. Not deployment or test metrics.'))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('tag')
    p.add_argument('--count',type=int,default=1536)
    p.add_argument('--batch',type=int,default=3)
    run(**vars(p.parse_args()))
