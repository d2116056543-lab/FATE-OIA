"""RGB-only matched DMRF objectives. The request is fixed when varying post-read inputs."""
import argparse
import copy
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from ci26_dmrf import RidgeMap, detail_at, loss
from ci26_dmrf_trial import batch_data, prepare, sample
from ci26_factor_bank import GROUPS, OWNER, TARGET
from ci26_gate_trial import score
from ci26_net_gate import decide, evaluate_gate, fields, net_routes
from ci26_null_rank import PairedField, paired_loss, subtract_shell
from ci26_transport import snapshot
from fate_oia.engine.ci26_base import atomic, digest_state, file_sha256, loader, prefix, task_state, truth


def report(data,key,nfit,order,seed):
    fit,rows = np.arange(nfit),np.arange(nfit,len(order))
    src = np.array([prefix(s) for s in order])
    y = data['y'].astype(bool)
    old = data['m'][rows]>=0
    x = fields(data,key,np.array(TARGET),np.array(OWNER))
    x['pre'][...,4] = data[key+'_addr'][:,np.r_[np.arange(6),OWNER]]
    if key=='paired':
        # If center equals shell there is zero purchased change. Retain shell in pre only.
        x['post']['pool'].fill(0.)
    changes,routes = evaluate_gate(x,fit,rows,y[fit],src)
    fit_only = np.zeros_like(x['m'],dtype=bool)
    fit_only[fit] = y[fit][:,x['labels']]
    net,_ = net_routes(x,fit,rows,fit_only,src)
    use,k = net.max(1)>0,net.argmax(1)
    r = x['ix'][rows,k]
    i = np.arange(len(rows))
    def freeze(mask):
        edited = np.zeros_like(old)
        for j in (k,r):
            edited[i,x['labels'][j]] = use & mask[i,j]
        return edited
    only,_ = decide(x,fit,rows,fit_only,('live',))
    np.testing.assert_array_equal(freeze(only['live']),changes['net_live'])
    # A single purchase supplies the action and the subtype scores of this group only.
    # Change the approval input, never the pre-read features or selected indices.
    for post in x['post'].values():
        post[:,6:,1] = post[:,list(OWNER),0]
        for g,(lo,hi) in enumerate(GROUPS):
            post[:,g,1] = post[:,6+lo:6+hi,0].mean(1)
    both,_ = decide(x,fit,rows,fit_only,tuple(x['post']))
    for mode,mask in both.items():
        changes['net_both_'+mode] = freeze(mask)
    stats,ci = score(changes,y[rows],old,src[rows],seed)
    signed = 2.*y[rows][:,x['labels']]-1.
    z = x['z'][rows]
    m = x['m'][rows]
    measured = x['post']['live'][rows,:,0]
    def risk(d):
        return np.logaddexp(0.,-signed*(z+d))
    effect = {}
    for mode in ('zero','pool','sham','donor','swap'):
        control = 0. if mode=='zero' else x['post'][mode][rows,:,0]
        gap = risk(control)-risk(measured)
        out = {}
        for task,sl in [('act',slice(6)),('exp',slice(6,None))]:
            for subset,mask in [('all',np.ones_like(m,bool)),('near',abs(m)<=.5),
                                ('miss',(m<0)&(signed>0)),('false_alarm',(m>=0)&(signed<0))]:
                selected = mask[:,sl]
                v = gap[:,sl][selected]
                out[task+'_'+subset] = [int(v.size),float(v.mean()) if v.size else None]
        effect[mode] = out
    print('BCE gain',key,effect['zero'],flush=True)
    print('Fixed route two signals',stats['net_both_live']['act'],stats['net_both_live']['exp'],flush=True)
    return dict(scores=stats,intervals=ci,routes=routes,bce_gain=effect)


def run(root,dest,tag,small=False):
    if dest.exists() or root.resolve() in dest.resolve().parents:
        raise ValueError('Use a new side report')
    meta,sha,cfg,ds,splits,net,dep = snapshot(root,tag)
    seed = meta['seed']
    initial = digest_state(task_state(net))
    reader = net.foundation.trunk.acquisition.reader
    batch = 6
    sizes = (60,36,60,60) if small else (3000,1500,3000,1002)
    ids,names = sample(ds,splits,meta,*sizes)
    torch.manual_seed(seed+415)
    projection = torch.linalg.qr(torch.randn(384,12)).Q.cuda()
    ridge = RidgeMap()
    def batches(role):
        n = 0
        for cpu in loader(ds,ids[role],cfg,batch,0,seed):
            if list(cpu['file_name'])!=names[role][n:n+batch] or len(cpu['file_name'])!=batch:
                raise RuntimeError('Order or size drift')
            n += batch
            yield cpu,batch_data(net,dep,cpu,reader,projection)
            if n%300==0 or n==len(ids[role]):
                print('NULL',role,n,torch.cuda.max_memory_reserved()//2**20,flush=True)
        if n!=len(ids[role]):
            raise RuntimeError('Lost input')
    for _,(s,z,m,g,shell) in batches('ridge'):
        grid = reader.center[None,:,None].expand(batch,-1,-1)
        ridge.add(g,torch.stack([shell,detail_at(s['raw'],grid,reader.offset).squeeze(2)],1))
    ridge.solve()
    base = PairedField()
    banks = torch.nn.ModuleDict({k:copy.deepcopy(base) for k in ('legacy','bce','paired')}).cuda()
    opt = torch.optim.AdamW(banks.parameters(),lr=.001,weight_decay=.01)
    def arguments(cpu,x):
        s,z,m,g,shell = x
        outer,mu = ridge.predict(g).unbind(1)
        return (s,dep,reader,shell-outer,mu,*prepare(s,m,cpu,reader))
    traces = {}
    opt.zero_grad(set_to_none=True)
    for t,(cpu,x) in enumerate(batches('proposal')):
        args = arguments(cpu,x)
        y = truth(cpu).float().cuda()
        for k,bank in banks.items():
            if k=='paired':
                a,b = bank.training_pair(*args[:7])
                obj = paired_loss(a,b,y,x[1],x[2])
                if t==0:
                    with torch.no_grad():
                        out = bank.eval()(*args)[0]
                        bank.train()
                        torch.testing.assert_close(a,out['live'],atol=2.e-6,rtol=1.e-5)
                        torch.testing.assert_close(b,out['pool'],atol=2.e-6,rtol=1.e-5)
            else:
                out = bank(*args)[0]
                rank,bce = loss(out,y,x[1],x[2])
                obj = rank+bce if k=='legacy' else bce
            if t==0:
                traces[k] = [float(torch.autograd.grad(v,bank.query,retain_graph=True)[0].norm()) for v in obj]
                if not all(np.isfinite(v) and v>0 for v in traces[k]):
                    raise RuntimeError('No query gradient')
            (obj.mean()*(batch/30)).backward()
        if (t+1)*batch%30==0:
            for bank in banks.values():
                torch.nn.utils.clip_grad_norm_(bank.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            opt.zero_grad(set_to_none=True)
    print('QUERY',traces,flush=True)
    banks.eval()
    chunks = []
    with torch.no_grad():
        for role in ('approval','route'):
            for cpu,x in batches(role):
                args = arguments(cpu,x)
                row = dict(y=truth(cpu),z=x[1],m=x[2],p=x[0]['p0'])
                for k,bank in banks.items():
                    out,_,addr = bank(*args)
                    row[k+'_addr'] = addr[:,:,0]
                    for mode,d in (subtract_shell(out) if k=='paired' else out).items():
                        p = k+'_'+mode+'_'
                        row[p+'a'],row[p+'r'],row[p+'g'] = d[:,:6],d[:,6:],torch.zeros_like(d[:,:6])
                chunks.append({k:v.cpu().numpy() for k,v in row.items()})
    data = {k:np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    if initial!=digest_state(task_state(net)) or not all(np.isfinite(v).all() for v in data.values()):
        raise RuntimeError('Primary drift or invalid observations')
    with threadpool_limits(limits=1):
        results = {k:report(data,k,sizes[2],names['approval']+names['route'],seed) for k in banks}
    inputs = [Path(__file__),*(Path(__file__).with_name('ci26_'+k+'.py') for k in
              ('null_rank','dmrf','dmrf_trial','factor_bank','factor_strength','net_gate','gate_trial','transport','locus_trial'))]
    atomic(dest,dict(identity=meta['identity'],base=sha,tag=tag,seed=seed,names=names,calibration=dep['hash'],
        batch=batch,steps=sizes[0]//30,query_gradients=traces,results=results,inputs={p.name:file_sha256(p) for p in inputs},
        scope='Frozen train-side RGB pilot. Live is a one-score post gate. Both adds a same-site partner score '
              'to the post gate only, fixed request. Pool in paired means the actual shell substituted for the center '
              '(zero raw difference). BCE statistics cover all 27 candidates with repeated turn actions, not executed edits.'))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for name in ('root','dest'):
        p.add_argument(name,type=Path)
    p.add_argument('tag')
    p.add_argument('--small',action='store_true')
    run(**vars(p.parse_args()))
