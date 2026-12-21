"""Train-only signed state-space vs marginal evidence with fixed real and placebo reads."""
import argparse
from pathlib import Path
import random

import numpy as np
import torch
import torch.nn.functional as F
from threadpoolctl import threadpool_limits

from ci26_combo_score import state_logits,ContrastHead,donors,twin_loss
from ci26_joint_check import guided,observe
from ci26_locus_trial import matched,two_reads
from ci26_map_bridge import source_intervals
from ci26_orth_score import residual
from ci26_transport import snapshot
from fate_oia.engine.ci26_base import atomic,digest_state,file_sha256,loader,prefix,task_state,truth
from fate_oia.engine.ci26_deploy import views,metrics,NAMES
from fate_oia.engine.ci26_eval import paired
from fate_oia.engine.ci26_learn import balanced,reader_splits
from fate_oia.engine.ci26_locked import displaced
from fate_oia.models.ci26_policy import start,margin


def transplant(reader,s,ins,index,ok):
    # Keep the recipient's exact two locations, operator and question. Only the
    # image supplying the 30 vectors changes. No cross-image access at deployment.
    n,q = index.shape
    active = F.one_hot(index,n).bool().permute(2,0,1).reshape(n,n*q) & ok.reshape(1,n*q)
    def expand(x):
        return x.flatten(0,1).unsqueeze(0).expand(n,-1,-1)
    v = reader.purchase(s,expand(ins['centers']),ins['op'].flatten()[None].expand(n,-1),active,
                        sites=expand(ins['sites']))
    return v[index,torch.arange(n*q,device=index.device).reshape(n,q)]


@torch.no_grad()
def extract(net,dep,cpu,edges):
    import hashlib
    pol = net.foundation.trunk.acquisition
    writer = pol.steps[0].proposal
    s = views(net,dict(image=cpu['image'].cuda()),dep,True)
    st = start(s)
    ins = guided(pol,s,st,0)
    m = margin(s,st)
    if not ins['legal'].all() or ins['op'].any():
        raise ValueError('Unmatched questions')
    z = state_logits(s['original'],s['flip'],dep)
    torch.testing.assert_close(z.softmax(-1)@dep['bits'],st['p'][:,:4],rtol=1.e-8,atol=1.e-10)
    context = writer.norm(writer.mix(torch.cat((ins['query'],ins['interaction']),-1)))
    def phi(obs):
        v = obs['content']*(1+context.tanh())
        return F.layer_norm(v,(v.size(-1),))
    live = observe(pol,s,st,0,ins)
    if edges is None:
        cells,sites,valid = displaced(pol.reader,ins,st)
        if not valid.all():
            raise ValueError('No legal control')
    else:
        salts = [int(hashlib.sha256(n.encode()).hexdigest()[:7],16) for n in cpu['file_name']]
        cells,sites = matched(ins['centers'],ins['sites'],pol.reader.center,torch.tensor(salts,device=m.device))
    v = pol.reader.purchase(s,cells,ins['op'],ins['legal'],sites=sites)
    wrong = observe(pol,s,st,0,ins,v)
    diag = lambda obs: obs['proposal'].diagonal(dim1=1,dim2=2)
    row = dict(z=st['z'],p=st['p'],m=m,y=truth(cpu).cuda(),states=z,real=phi(live),sham=phi(wrong),
               current=diag(live),current_sham=diag(wrong))
    if edges is not None:
        src = torch.tensor(np.unique([prefix(n) for n in cpu['file_name']],return_inverse=True)[1],device=m.device)
        ix,ok = donors(m,src,edges)
        identity = torch.arange(len(m),device=m.device)[:,None].expand_as(ix)
        same = transplant(pol.reader,s,ins,identity,torch.ones_like(ok))
        torch.testing.assert_close(same,live['values'],rtol=1.e-5,atol=1.e-5)
        swapped = observe(pol,s,st,0,ins,transplant(pol.reader,s,ins,ix,ok))
        row.update(other=phi(swapped),ok=ok,current_other=diag(swapped))
    return row


def batches(net,dep,ds,ids,cfg,batch,seed,edges=None):
    rows,names = [],[]
    for cpu in loader(ds,ids,cfg,batch,0,seed):
        rows.append(extract(net,dep,cpu,edges))
        names.extend(cpu['file_name'])
        if len(names)%30==0:
            if names[-30:]!=[ds.samples[i].file_name for i in ids[len(names)-30:len(names)]]:
                raise ValueError('Input order drift')
            yield {k:torch.cat([r[k] for r in rows]) for k in rows[0]}
            rows.clear()
            if len(names)%300==0 or len(names)==len(ids):
                print('FIT' if edges is None else 'HOLD',len(names),torch.cuda.max_memory_reserved()//2**20,flush=True)
    if len(names)!=len(ids) or rows:
        raise ValueError('Incomplete batch')


def fit(heads,stream,bits,lr):
    opt = torch.optim.AdamW(heads.parameters(),lr=lr,weight_decay=.01)
    trace,margins = [],[]
    for x in stream:
        opt.zero_grad(set_to_none=True)
        y,m,p = x['y'],x['m'],x['p']
        margins.append(m.abs().cpu())
        w = ((p>0)&(p<1)).float()
        r = residual(y,m,p,w)
        line = {}
        for k,h in heads.items():
            live,wrong = (h(x[q],x['states'],bits) for q in ('real','sham'))
            if not trace and (live.count_nonzero() or wrong.count_nonzero()):
                raise ValueError('Nonzero start')
            terms = twin_loss(live,wrong,y,m,miss=k=='miss',anchor=r if k=='anchor' else None)
            loss = balanced(terms,w)
            loss.backward()
            # Separate clipping keeps the reason update independent of the action ablation.
            g = [float(torch.nn.utils.clip_grad_norm_([v],1.,error_if_nonfinite=True)) for v in (h.a,h.r)]
            line[k] = [float(loss.detach()),*g]
        opt.step()
        trace.append(line)
    for k,h in heads.items():
        if not h.a.count_nonzero() or not h.r.count_nonzero():
            raise RuntimeError('Inert readout: '+k)
        if k!='anchor':
            torch.testing.assert_close(h.r,heads['state'].r,rtol=0,atol=0)
    edges = torch.quantile(torch.cat(margins),torch.arange(1,10)/10,dim=0).cuda()
    return trace,edges


@torch.no_grad()
def evaluate(heads,stream,dep,names,seed):
    rows = []
    for x in stream:
        result = {k:x[k] for k in ('m','p','z','y','ok','current','current_sham','current_other')}
        for k,h in heads.items():
            for mode in ('real','sham','other'):
                result[k+('' if mode=='real' else '_'+mode)] = h(x[mode],x['states'],dep['bits'])
        rows.append({k:v.cpu().double().numpy() for k,v in result.items()})
    table = {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    m,p,z,y,ok = [table.pop(k) for k in ('m','p','z','y','ok')]
    y,ok = y.astype(bool),ok.astype(bool)
    tau = dep['tau'].cpu().numpy()
    cut = np.log(tau/(1-tau))
    original = p>=tau
    if not np.array_equal(original,m>=0):
        raise AssertionError('Initial decisions shifted')
    ask = two_reads(torch.from_numpy(m)).numpy()
    groups = np.asarray([prefix(n) for n in names])
    if (ask.sum(1)>2).any():
        raise AssertionError('More than two reads')
    tasks = (('act',slice(4)),('exp',slice(4,None)))
    table['zero'] = np.zeros_like(m)
    pred,gains,output = {},{},{}
    for k,d in table.items():
        if not np.isfinite(d).all() or abs(d).max()>1.50001:
            raise ValueError('Out of bounds')
        d = np.where((p>0)&(p<1),d,0.)
        if k.endswith('_other'):
            d = np.where(ok,d,0.)
        b = np.where(ask&(d!=0),z+d>=cut,original)
        pred[k] = b
        gains[k] = np.logaddexp(0,z)-np.logaddexp(0,z+d)+y*d
        if k.endswith('_other'):
            continue
        output[k] = metrics(y,b)
        for t,sl in tasks:
            ch = (original!=b)[:,sl]
            correct = (b==y)[:,sl]
            target = y[:,sl]
            a = ask[:,sl]
            output[k][t] = dict(add_good=int((ch&correct&target).sum()),add_bad=int((ch&~correct&~target).sum()),
                drop_good=int((ch&correct&~target).sum()),drop_bad=int((ch&~correct&target).sum()),
                negative=float((d[:,sl][a]<0).mean()) if a.any() else None)
        if not k.endswith('_sham'):
            print(k,*[round(output[k][a],6) for a in NAMES],flush=True)
    effects,intervals = {},{}
    for k in ['current',*heads]:
        effects[k] = {}
        controls = ['zero',k+'_sham']+(['bit'] if k in ('state','miss','anchor') else [])
        if k in ('miss','anchor'):
            controls += ['state']
        intervals[k] = paired(y,dict(live=pred[k],**{q:pred[q] for q in controls}),groups,2000,seed)
        for t,sl in tasks:
            a = ask[:,sl]
            miss = a&y[:,sl]&~original[:,sl]
            effects[k][t] = {}
            for scope,mask in [('asked',a),('miss',miss),('donor',a&ok[:,sl]),('dense_donor',ok[:,sl])]:
                refs = ['zero',k+'_sham']+([k+'_other'] if 'donor' in scope else [])
                diffs = {q:(gains[k]-gains[q])[:,sl] for q in refs}
                effects[k][t][scope] = dict(n=int(mask.sum()),gain=source_intervals(diffs,mask,groups,seed))
    return dict(scores=output,effects=effects,intervals=intervals,requests=np.bincount(ask.sum(1),minlength=3).tolist())


def run(root,dest,tag,train_n,hold,batch):
    if dest.exists() or root.resolve() in dest.resolve().parents or min(train_n,hold,batch)<1 or train_n%30 or hold%30 or 30%batch:
        raise ValueError('Use a fresh report and complete batches')
    meta,sha,cfg,ds,splits,net,dep = snapshot(root,tag)
    before = digest_state(task_state(net))
    seed = meta['seed']
    roles = reader_splits(ds,splits,meta['config']['repair'])
    rng = random.Random(seed+481)
    a,b = rng.sample(roles['proposal'],train_n),rng.sample(roles['route'],hold)
    def names(ids):
        return [ds.samples[i].file_name for i in ids]
    groups = [set(map(prefix,names(ids))) for ids in (a,b,roles['C'])]
    if len(set.union(*groups))!=sum(map(len,groups)):
        raise ValueError('Source overlap')
    dim = net.foundation.trunk.acquisition.steps[0].proposal.content.out_features
    heads = torch.nn.ModuleDict({k:ContrastHead(dim,len(dep['bits']),k=='bit') for k in
                                 ('bit','state','miss','anchor')}).cuda()
    def feed(ids,edges=None):
        return batches(net,dep,ds,ids,cfg,batch,seed,edges)
    trace,edges = fit(heads,feed(a),dep['bits'],meta['config']['head_lr'])
    with threadpool_limits(limits=1):
        report = evaluate(heads.eval(),feed(b,edges),dep,names(b),seed)
    if before!=digest_state(task_state(net)):
        raise RuntimeError('Primary drift')
    files = [Path(__file__),*(Path(__file__).with_name('ci26_'+k+'.py') for k in
             ('combo_score','orth_score','joint_check','transport','map_bridge','locus_trial'))]
    atomic(dest,dict(tag=tag,base=sha,identity=meta['identity'],calibration=dep['hash'],batch=batch,
        train=names(a),hold=names(b),trace=trace,edges=edges.tolist(),states=dep['bits'].tolist(),
        inputs={v.name:file_sha256(v) for v in files},report=report,
        scope='Train RGB only. Primary saw all rows. Frozen first guided read features. Only new linear heads '
            'receive gradients. No change to thresholds or primary. Same-area same-row/sector displaced control. '
            'Same-address cross-source donors matched in batch on label, side and fit margin decile. '
            'At most one closest question per task. Not approved, not a two-step strategy.'))


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('dest',type=Path)
    ap.add_argument('tag')
    for k,n in (('train_n',3000),('hold',1500),('batch',6)):
        ap.add_argument('--'+k,type=int,default=n)
    run(**vars(ap.parse_args()))
