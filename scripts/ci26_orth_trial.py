"""Frozen CI26 addresses; isolate frame, nuisance reward, and localization pressure."""
import argparse
import copy
import hashlib
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from threadpoolctl import threadpool_limits

from ci26_calibration_cross import locked_pairs,stats
from ci26_joint_check import guided,observe,moved
from ci26_locus_trial import two_reads
from ci26_map_bridge import source_intervals
from ci26_orth_score import residual,objective
from ci26_sidefit import WriterTrial,dc_modes
from ci26_transport import snapshot
from fate_oia.engine.ci26_base import atomic,digest_state,file_sha256,loader,prefix,task_state,truth
from fate_oia.engine.ci26_deploy import views,metrics,NAMES
from fate_oia.engine.ci26_eval import paired
from fate_oia.engine.ci26_learn import balanced,reader_splits
from fate_oia.engine.ci26_locked import displaced
from fate_oia.models.ci26_policy import start,margin


@torch.no_grad()
def features(net,dep,cpu,hold):
    pol = net.foundation.trunk.acquisition
    s = views(net,dict(image=cpu['image'].cuda()),dep,True)
    st = start(s)
    ins = guided(pol,s,st,0)
    if not ins['legal'].all() or ins['op'].any():
        raise RuntimeError('Expected guided first read')
    real = observe(pol,s,st,0,ins)
    if hold:
        alt = moved(pol,s,st,ins)
        cells,sites = alt['centers'],alt['sites']
    else:
        cells,sites,ok = displaced(pol.reader,ins,st)
        if not ok.all():
            raise RuntimeError('Invalid sham')
    v = pol.reader.purchase(s,cells,ins['op'],ins['legal'],sites=sites)
    other = observe(pol,s,st,0,ins,v)
    x = {k:ins[k] for k in ('permission','query','interaction')}
    x.update(raw=s['original'],m=margin(s,st),p=st['p'],z=st['z'],y=truth(cpu).cuda(),
             locked=(st['p']<=0)|(st['p']>=1),live=real['proposal'].diagonal(dim1=1,dim2=2),
             live_sham=other['proposal'].diagonal(dim1=1,dim2=2),e=real['e'],other_e=other['e'],
             dc=dc_modes(s['detail'],ins['sites'],pol.reader.offset),
             other_dc=dc_modes(s['detail'],sites,pol.reader.offset))
    return x


def batches(net,dep,ds,ids,cfg,batch,seed,hold):
    names,rows = [],[]
    for cpu in loader(ds,ids,cfg,batch,0,seed):
        rows.append(features(net,dep,cpu,hold))
        names.extend(cpu['file_name'])
        if len(names)%30==0:
            if names[-30:]!=[ds.samples[i].file_name for i in ids[len(names)-30:len(names)]]:
                raise ValueError('Unexpected order')
            yield {k:torch.cat([r[k] for r in rows]) for k in rows[0]}
            rows.clear()
            if len(names)%300==0 or len(names)==len(ids):
                print('CHECK' if hold else 'FIT',len(names),torch.cuda.max_memory_reserved()//2**20,flush=True)
    if len(names)!=len(ids) or rows:
        raise ValueError('Incomplete pass')


def train(heads,stream,lr):
    opt = torch.optim.AdamW(heads.parameters(),lr=lr,weight_decay=.01)
    trace = []
    for x in stream:
        opt.zero_grad(set_to_none=True)
        w = (.25+torch.exp(-x['m'].abs()))*~x['locked']
        r = residual(x['y'],x['m'],x['p'],w)
        line = {}
        for key,head in heads.items():
            dc = not key.endswith('_no_dc')
            d = head(x,dc)
            if not trace and d.count_nonzero():
                raise ValueError('Nonzero initial proposal')
            if key in ('raw','deploy'):
                z = x['raw'] if key=='raw' else x['z']
                loss = F.binary_cross_entropy_with_logits(z+d,x['y'],reduction='none')
            elif key=='quadratic':
                loss = objective(d,x['y']-x['p'].float())
            else:
                loss = objective(d,r,head(x,dc,True) if key.startswith('null') else None)
            val = balanced(loss,w)
            val.backward()
            g = torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
            line[key] = [float(val.detach()),float(g)]
        opt.step()
        trace.append(line)
    if any(not any(t[k][1]>0 for t in trace) for k in heads):
        raise AssertionError('No signal')
    return trace


@torch.no_grad()
def evaluate(heads,stream,tau,names,seed):
    rows = []
    for x in stream:
        q = {k:x[k] for k in ('live','live_sham','z','p','y','m')}
        for k,h in heads.items():
            q[k] = h(x,not k.endswith('_no_dc'))
            q[k+'_sham'] = h(x,not k.endswith('_no_dc'),True)
        rows.append({k:v.double().cpu().numpy() for k,v in q.items()})
    table = {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    y,z,p,m = (table.pop(k) for k in ('y','z','p','m'))
    y = y.astype(bool)
    groups = np.array([prefix(s) for s in names])
    fold = np.array([hashlib.sha256(n.encode()).digest()[0]%2==0 for n in groups])
    if not np.array_equal(m>=0,p>=tau):
        raise ValueError('Boundary changed')
    ask = two_reads(torch.from_numpy(m)).numpy()
    if (ask.sum(1)>2).any():
        raise ValueError('Unmatched budget')
    table['zero'] = np.zeros_like(m)
    tasks = [('act',slice(4)),('exp',slice(4,None))]
    pairs = {k:locked_pairs(m[:,sl],groups,fold) for k,sl in tasks}
    pred,out,bce = {},{},{}
    for key,d in table.items():
        if not np.isfinite(d).all() or abs(d).max()>1.50001:
            raise ValueError('Bad write')
        bits = np.where(ask & (d!=0),z+d>=np.log(tau/(1-tau)),p>=tau)
        pred[key] = bits
        bce[key] = np.logaddexp(0,z)-np.logaddexp(0,z+d)+y*d
        out[key] = metrics(y,bits)
        for k,sl in tasks:
            a = ask[:,sl]
            ch = (bits!=(p>=tau))[:,sl]
            good = (bits==y)[:,sl]
            target = y[:,sl]
            out[key][k] = dict(dense=stats(target,z[:,sl],p[:,sl],tau[sl],d[:,sl],pairs[k]),
                 add_good=int((ch&good&target).sum()),add_bad=int((ch&~good&~target).sum()),
                 drop_good=int((ch&good&~target).sum()),drop_bad=int((ch&~good&target).sum()),
                 neg_frac=float((d[:,sl][a]<0).mean()) if a.any() else None)
        if not key.endswith('_sham'):
            print(key,*[round(out[key][k],6) for k in NAMES],flush=True)
    intervals,delta = {},{}
    for name in ('orth','null'):
        controls = ('zero','deploy','quadratic',name+'_sham')
        intervals[name] = paired(y,dict(live=pred[name],**{k:pred[k] for k in controls}),groups,2000,seed)
        delta[name] = {t:source_intervals({k:(bce[name]-bce[k])[:,sl] for k in controls},ask[:,sl],groups,seed)
                       for t,sl in tasks}
    return dict(scores=out,intervals=intervals,conditional_bce=delta,requests=np.bincount(ask.sum(1),minlength=3).tolist())


def run(root,dest,tag,train_n,hold,batch):
    if dest.exists() or root.resolve() in dest.resolve().parents or min(train_n,hold,batch)<1 or train_n%30 or hold%30 or 30%batch:
        raise ValueError('Use a fresh report and complete batches of 30')
    meta,sha,cfg,ds,splits,net,dep = snapshot(root,tag)
    before = digest_state(task_state(net))
    seed = meta['seed']
    roles = reader_splits(ds,splits,meta['config']['repair'])
    rng = random.Random(seed+481)
    a,b = rng.sample(roles['proposal'],train_n),rng.sample(roles['route'],hold)
    def filenames(ids):
        return [ds.samples[i].file_name for i in ids]
    groups = [set(map(prefix,filenames(ids))) for ids in (a,b,roles['C'])]
    if len(set.union(*groups))!=sum(map(len,groups)):
        raise ValueError('Source overlap')
    original = WriterTrial(net.foundation.trunk.acquisition.steps[0].proposal)
    heads = torch.nn.ModuleDict({k:copy.deepcopy(original) for k in
                               ('raw','deploy','quadratic','orth','orth_no_dc','null','null_no_dc')})
    def feed(ids,check):
        return batches(net,dep,ds,ids,cfg,batch,seed,check)
    trace = train(heads,feed(a,False),meta['config']['head_lr'])
    with threadpool_limits(limits=1):
        report = evaluate(heads.eval(),feed(b,True),dep['tau'].cpu().numpy(),filenames(b),seed)
    if before!=digest_state(task_state(net)):
        raise RuntimeError('Original model was modified')
    inputs = [Path(__file__),*(Path(__file__).with_name('ci26_'+k+'.py') for k in
             ('orth_score','sidefit','transport','map_bridge','joint_check','locus_trial','calibration_cross'))]
    atomic(dest,dict(identity=meta['identity'],base=sha,tag=tag,calibration=dep['hash'],batch=batch,
        train=filenames(a),hold=filenames(b),initial=digest_state(original.state_dict()),trace=trace,
        inputs={p.name:file_sha256(p) for p in inputs},report=report,
        scope='RGB train only. Primary saw all. Equal writer initialization, deployed questions and weights. '
            'raw changes the BCE reference only. Dense stats all labels, F1 nearest question per task within 1.5. '
            'Sham penalty uses a random same-band move; replay uses fixed same-band move. No route or approval.'))


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('dest',type=Path)
    ap.add_argument('tag')
    for k,n in (('train_n',3000),('hold',1500),('batch',6)):
        ap.add_argument('--'+k,type=int,default=n)
    run(**vars(ap.parse_args()))
