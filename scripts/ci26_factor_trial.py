"""Factor-before-location study; no deployed policy, threshold fitting or test gradients."""
import argparse
import copy
import hashlib
from pathlib import Path
import random
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from ci26_combo_score import state_logits
from ci26_factor_bank import (Factors, TARGET, OWNER, GROUPS, POLARITY, conditional_donors,
                              group_targets, losses, marginal, rivals, state_margin)
from ci26_locus_trial import matched
from ci26_map_bridge import source_intervals
from ci26_transport import snapshot
from fate_oia.engine.ci26_base import atomic,digest_state,file_sha256,loader,prefix,task_state,truth
from fate_oia.engine.ci26_deploy import metrics,views,NAMES
from fate_oia.engine.ci26_eval import paired
from fate_oia.engine.ci26_learn import reader_splits
from fate_oia.models.ci26_policy import start,margin


def draw(bank,raw,reader,salts,donors,eval_mode):
    v,gate,pool,cells,sites = bank.spatial(raw)
    other,wrong = matched(cells,sites,reader.center,salts)
    if not torch.equal((sites//80//5)*16+sites%80//5,cells):
        raise RuntimeError('Site outside cell')
    e = bank.read(v,gate,sites)
    out = dict(live=bank.heads(e),pool=bank.heads(pool))
    with torch.no_grad():
        out['sham'] = bank.heads(bank.read(v,gate,wrong))
        out['donor'] = bank.heads(bank.read(v,gate,sites,donors))
        if eval_mode:
            out['swap'] = bank.heads(bank.read(v,gate,sites[:,[1,0,3,2,5,4]]))
    return out,cells,gate


def batch_inputs(net,dep,cpu):
    src = np.unique([prefix(n) for n in cpu['file_name']],return_inverse=True)[1]
    s = views(net,dict(image=cpu['image'].cuda()),dep,True)
    st = start(s)
    y = truth(cpu).float().cuda()
    m = margin(s,st)
    if not torch.equal(m>=0,st['p']>=dep['tau']):
        raise ValueError('Decision mismatch')
    state = state_logits(s['original'],s['flip'],dep)
    salts = [int(hashlib.sha256(n.encode()).hexdigest()[:7],16) for n in cpu['file_name']]
    # The donor sees identical sites and recipient layer weights. Select by action margin,
    # never by the gold state, hidden evidence, reason prediction or label values.
    src = torch.as_tensor(src,device=m.device)
    d = m[:,list(TARGET)]
    cost = (d[:,None]-d[None,:]).abs().masked_fill((src[:,None]==src[None,:])[:,:,None],torch.inf)
    if not torch.isfinite(cost.amin(1)).all():
        raise ValueError('No independent source in batch')
    return dict(raw=s['raw'],salts=torch.tensor(salts,device=m.device),donors=cost.argmin(1),
                y=y,m=m,z=st['z'],p=st['p'],state=state)


def fit(banks,net,dep,ds,cfg,ids,batch,seed,passes):
    opt = torch.optim.AdamW(banks.parameters(),lr=.001,weight_decay=.01)
    reader = net.foundation.trunk.acquisition.reader
    traces = []
    for ep in range(passes):
        seq = random.Random(seed+997*ep).sample(ids,len(ids)) if ep else ids
        names = [ds.samples[i].file_name for i in seq]
        raw = np.asarray([ds.samples[i].action+ds.samples[i].reason for i in seq])
        shuffled,mask = conditional_donors(raw,[prefix(n) for n in names],seed+ep)
        fine = torch.tensor(shuffled,device='cuda',dtype=torch.float32)
        valid = torch.tensor(mask,device='cuda')
        count = group_targets(torch.tensor(raw,device='cuda')).sum(0)
        scale = ((len(seq)-count)/count.clamp_min(1)).sqrt().clamp(.5,6)
        totals = {k:[] for k in banks}
        grads = {k:[] for k in banks}
        n = 0
        opt.zero_grad(set_to_none=True)
        for cpu in loader(ds,seq,cfg,batch,0,seed):
            idx = slice(n,n+batch)
            if names[idx]!=list(cpu['file_name']):
                raise RuntimeError('Wrong training order')
            x = batch_inputs(net,dep,cpu)
            if not np.array_equal(raw[idx],x['y'].cpu().numpy()):
                raise RuntimeError('Wrong training targets')
            for key,bank in banks.items():
                out,_,_ = draw(bank,x['raw'],reader,x['salts'],x['donors'],False)
                target = fine[idx] if key=='permuted' else x['y'][:,4:]
                terms = losses(out,x['y'],x['z'],x['m'],target,valid[idx],scale)
                objective = terms['group']+terms['local']+terms['action']+terms['reason']
                if key!='group':
                    objective = objective + .35*terms['typed']
                (objective*(batch/30)).backward()
                totals[key].append(torch.stack([t.detach() for t in terms.values()]))
                del out,terms,objective
            n += batch
            if n%30==0:
                for key,bank in banks.items():
                    g = [getattr(bank,k).grad.norm() for k in ('query','mix','proj','combo','reason')]
                    grads[key].append(torch.stack(g).detach())
                    torch.nn.utils.clip_grad_norm_(bank.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                opt.zero_grad(set_to_none=True)
            if n%300==0 or n==len(seq):
                print('FACTOR FIT',ep+1,n,torch.cuda.max_memory_reserved()//2**20,flush=True)
        if n!=len(ids):
            raise RuntimeError('Partial training pass')
        trace = dict(used=mask.sum(0).tolist(),changed=(shuffled!=raw[:,4:]).sum(0).tolist(),scale=scale.tolist())
        for k in banks:
            grad = torch.stack(grads[k])
            if not (grad.sum(0)>0).all():
                raise RuntimeError('Inactive component '+k)
            loss = torch.stack(totals[k])
            trace[k] = dict(gradient=grad.mean(0).tolist(),start=loss[:10].mean(0).tolist(),
                            end=loss[-10:].mean(0).tolist(),steps=len(grad))
        traces.append(trace)
    return traces


@torch.no_grad()
def collect(banks,net,dep,ds,cfg,ids,batch,seed):
    rows,order = [],[]
    reader = net.foundation.trunk.acquisition.reader
    for cpu in loader(ds,ids,cfg,batch,0,seed):
        x = batch_inputs(net,dep,cpu)
        row = {k:x[k] for k in ('m','z','p','y')}
        row['group'] = group_targets(x['y'])
        ids_y = rivals(x['y'],x['z'])
        for key,bank in banks.items():
            out,cells,gate = draw(bank,x['raw'],reader,x['salts'],x['donors'],True)
            row[key+'_cells'] = cells
            row[key+'_gate'] = gate
            for mode,heads in out.items():
                match = key+'_'+mode+'_'
                row[match+'a'] = marginal(heads['state'],x['state'],dep['bits'])
                row[match+'r'] = 1.5*heads['reason'].tanh()
                row[match+'g'] = heads['group']
                row[match+'u'] = state_margin(heads['state'],ids_y)
        rows.append({k:v.cpu().numpy() for k,v in row.items()})
        order.extend(cpu['file_name'])
        if len(order)%300==0 or len(order)==len(ids):
            print('FACTOR CHECK',len(order),torch.cuda.max_memory_reserved()//2**20,flush=True)
    if order!=[ds.samples[i].file_name for i in ids]:
        raise ValueError('Holdout drift')
    return {k:np.concatenate([v[k] for v in rows]) for k in rows[0]},order


def report(data,key,names,seed):
    z,m,p,y = [data[k].astype(float) for k in ('z','m','p','y')]
    y = y.astype(bool)
    src = np.array([prefix(n) for n in names])
    old = m>=0
    n = len(m)
    ix = np.arange(n)
    def val(mode,k):
        return data[key+'_'+mode+'_'+k].astype(float)
    group = data['group'].astype(bool)
    target = np.array(TARGET)
    owner = np.array(OWNER)
    # One pre-read request per image, chosen before looking at any local output.
    # This is deliberately not an approval, an adaptive stopping rule, or a timing test.
    score = -np.abs(m[:,target])-np.logaddexp(0,-val('pool','g'))
    k = score.argmax(1)
    a = target[k]
    r = np.where(owner[None]==k[:,None],abs(m[:,4:]),np.inf).argmin(1)+4
    chosen = np.zeros_like(old)
    chosen[ix,a] = True
    chosen[ix,r] = True
    shifts = dict(zero=np.zeros_like(m))
    for mode in ('live','sham','donor','swap','pool'):
        d = np.zeros_like(m)
        d[ix,a] = val(mode,'a')[ix,k]
        d[ix,r] = val(mode,'r')[ix,r-4]
        shifts[mode] = np.where((p>0)&(p<1),d,0.)
        if not np.isfinite(d).all() or abs(d).max()>1.500001:
            raise ValueError('Invalid edit')
    preds = {s:(m+d>=0) for s,d in shifts.items()}
    bce = {s:np.logaddexp(0,z)-np.logaddexp(0,z+d)+y*d for s,d in shifts.items()}
    scores = {s:metrics(y,b) for s,b in preds.items()}
    for s,b in preds.items():
        for task,sl in [('act',slice(4)),('exp',slice(4,None))]:
            add = (b & ~old)[:,sl]
            drop = (~b & old)[:,sl]
            gt = y[:,sl]
            scores[s][task] = [int((add & gt).sum()),int((add & ~gt).sum()),int((drop & ~gt).sum()),int((drop & gt).sum())]
    refs = ('zero','sham','donor','swap','pool')
    effects = {}
    for task,sl in [('act',slice(4)),('exp',slice(4,None))]:
        diff = {s:(bce['live']-bce[s])[:,sl] for s in refs}
        for q,mask in [('chosen',chosen),('miss',chosen & ~old & y)]:
            effects[task+'_'+q] = dict(n=int(mask[:,sl].sum()),gain=source_intervals(diff,mask[:,sl],src,seed))
    picked = np.arange(6)[None,:]==k[:,None]
    for q,mask in [('all',np.ones_like(group)),('chosen',picked),('present',group)]:
        effects['margin_'+q] = source_intervals({s:val('live','u')-val(s,'u') for s in refs[1:]},mask,src,seed)
    group_scores = {}
    for mode in ('pool','live','sham','donor','swap'):
        g = val(mode,'g')
        group_scores[mode] = dict(bce=(np.logaddexp(0,g)-group*g).mean(0).tolist(),
            gap=[float(v[pos].mean()-v[~pos].mean()) if pos.any() and not pos.all() else None
                 for v,pos in zip(g.T,group.T)])
    print('CHECK',key,*[round(scores['live'][j],6) for j in NAMES],scores['live']['act'],scores['live']['exp'],flush=True)
    return dict(scores=scores,groups=group_scores,effects=effects,selection=np.bincount(k,minlength=6).tolist(),
                gate=data[key+'_gate'].mean(0).tolist(),intervals=paired(y,preds,src,2000,seed))


def run(root,dest,tag,train_n,hold,batch,passes):
    if dest.exists() or root.resolve() in dest.resolve().parents or min(train_n,hold,passes)<1 or batch<2 or 30%batch or train_n%30 or hold%batch:
        raise ValueError('Use a fresh report, full groups and matched donor batches')
    meta,sha,cfg,ds,splits,net,dep = snapshot(root,tag)
    primary = digest_state(task_state(net))
    seed = meta['seed']
    roles = reader_splits(ds,splits,meta['config']['repair'])
    rng = random.Random(seed+481)
    a,b = rng.sample(roles['proposal'],train_n), rng.sample(roles['route'],hold)
    def names(ids):
        return [ds.samples[i].file_name for i in ids]
    groups = [set(map(prefix,names(ix))) for ix in (a,b,roles['C'])]
    if len(set.union(*groups))!=sum(map(len,groups)):
        raise ValueError('Role overlap')
    torch.manual_seed(seed+314)
    model = Factors().cuda()
    banks = torch.nn.ModuleDict({k:copy.deepcopy(model) for k in ('group','typed','permuted')})
    before = digest_state(model.state_dict())
    trace = fit(banks,net,dep,ds,cfg,a,batch,seed,passes)
    data,order = collect(banks.eval(),net,dep,ds,cfg,b,batch,seed)
    with threadpool_limits(limits=1):
        results = {k:report(data,k,order,seed) for k in banks}
    if primary!=digest_state(task_state(net)):
        raise RuntimeError('Primary drift')
    files = [Path(__file__),*(Path(__file__).with_name('ci26_'+k+'.py') for k in
             ('factor_bank','combo_score','locus_trial','map_bridge','transport'))]
    atomic(dest,dict(identity=meta['identity'],base=sha,tag=tag,calibration=dep['hash'],seed=seed,
        train=names(a),hold=order,batch=batch,passes=passes,initial=before,trace=trace,report=results,
        labels=dict(group=GROUPS,action=TARGET,sign=POLARITY),inputs={p.name:file_sha256(p) for p in files},
        scope='Train RGB only, primary already saw all images. Six dense factor queries per layer. '
              'Evaluate one fixed pre-read request, no approval, stop or second read. Enumerate controls offline. '
              'Same factor donor in microbatch, different source and nearest initial action margin. '
              'Selected task counts are add-good/add-bad/drop-good/drop-bad. Pool reuses local readout. '
              'Bootstrap intervals conditional on donor assignment, no adjustment for donor dependence.'))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('tag')
    for k,n in (('train_n',3000),('hold',1500),('batch',6),('passes',1)):
        p.add_argument('--'+k,type=int,default=n)
    run(**vars(p.parse_args()))
