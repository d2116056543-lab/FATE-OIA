"""Train-side first-window experiment. Never fit to the route or test labels."""
import argparse
import copy
from pathlib import Path
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from ci26_csr import WindowWriter, choose_window, condition, gather_maps, observations, objective
from ci26_dmrf import RidgeMap
from ci26_dmrf_trial import sample
from ci26_csr_gate import summarize
from ci26_native_read import decode
from ci26_transport import snapshot
from fate_oia.engine.ci26_base import atomic, digest_state, file_sha256, prefix, task_state
from fate_oia.engine.ci26_deploy import views
from fate_oia.models.ci26_policy import margin, start


def pilot(root,dest,tag,small=False):
    if dest.exists() or root.resolve() in dest.resolve().parents:
        raise ValueError('Use an unused side path')
    meta,sha,_,ds,splits,net,dep = snapshot(root,tag)
    initial = digest_state(task_state(net))
    seed = meta['seed']
    sizes = (60,36,60,60) if small else (3000,1500,3000,1002)
    ids,names = sample(ds,splits,meta,*sizes)
    reader = net.foundation.trunk.acquisition.reader
    torch.manual_seed(seed+415)
    projection = torch.linalg.qr(torch.randn(384,12)).Q.cuda()
    batch = 6
    clock = time.monotonic()
    counts = {}
    def stream(role):
        rng = np.random.default_rng(seed+('ridge','proposal','approval','route').index(role))
        hist = torch.zeros(6,device='cuda',dtype=torch.long)
        for a in range(0,len(ids[role]),batch):
            part = ids[role][a:a+batch]
            files = names[role][a:a+batch]
            if len(part)!=batch or files!=[ds.samples[i].file_name for i in part]:
                raise ValueError('Incomplete batch')
            low,images = decode(ds,part)
            s = views(net,dict(image=low.cuda()),dep,True)
            state = start(s)
            z,m = state['z'],margin(s,state)
            if not torch.equal(m>=0,s['p0']>=s['tau']):
                raise ValueError('Threshold disagreement')
            bias = gather_maps(s,reader)
            index,price = choose_window(bias,m)
            donor = None
            if role in ('ridge','proposal'):
                index = torch.as_tensor(rng.permutation(6),device=m.device,dtype=torch.long)
            else:
                src = np.array([prefix(f) for f in files])
                wrong = torch.as_tensor(src[:,None]==src[None,:],device=m.device)
                dist = torch.cdist(m[:,:4].clamp(-5,5),m[:,:4].clamp(-5,5))
                if wrong.all(1).any():
                    raise RuntimeError('No disjoint source')
                donor = dist.masked_fill(wrong,torch.inf).argmin(1)
            hist += torch.bincount(index,minlength=6)
            ctx,q,hint = condition(s,z,projection,index,bias)
            values = observations(net.foundation.dino,low,images,index,q,hint,donor)
            y = None if role=='ridge' else torch.tensor([list(ds.samples[i].action)+list(ds.samples[i].reason)
                                                       for i in part],device=z.device,dtype=torch.float32)
            yield s,z,m,y,ctx,values,index,price
            n = a+batch
            if n%300==0 or n==len(ids[role]):
                print('CSR',role,n,round(time.monotonic()-clock,1),torch.cuda.max_memory_reserved()//2**20,
                      hist.tolist(),flush=True)
        counts[role] = hist.tolist()
    ridge = RidgeMap()
    for _,_,_,_,ctx,v,_,_ in stream('ridge'):
        ridge.add(ctx,torch.stack([v['hi'],v['lo']],1))
    ridge.solve()
    base = WindowWriter()
    heads = torch.nn.ModuleDict({k:copy.deepcopy(base) for k in ('hi','lo','detail')}).cuda()
    opt = torch.optim.AdamW(heads.parameters(),lr=.001,weight_decay=.01)
    grad = {}
    def subtract(ctx,v):
        h,l = ridge.predict(ctx).unbind(1)
        r = dict(hi=v['hi']-h,lo=v['lo']-l)
        r['detail'] = r['hi']-r['lo']
        return r
    opt.zero_grad(set_to_none=True)
    for t,(s,z,m,y,ctx,v,_,_) in enumerate(stream('proposal')):
        residual = subtract(ctx,v)
        for name,head in heads.items():
            d = head(residual[name],s,dep,m)
            losses = objective(d,y,m,dep)
            if not t:
                grad[name] = [float(torch.autograd.grad(l,head.proj,retain_graph=True)[0].norm()) for l in losses]
                if not all(np.isfinite(g) and g>0 for g in grad[name]):
                    raise RuntimeError('Missing reader gradient')
                if torch.count_nonzero(head(torch.zeros_like(residual[name]),s,dep,m)):
                    raise RuntimeError('Null content changed an output')
            (losses.mean()*batch/30).backward()
        if (t+1)*batch%30==0:
            for head in heads.values():
                torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            opt.zero_grad(set_to_none=True)
    print('CSR gradient',grad,flush=True)
    heads.eval()
    chunks = []
    energies = torch.zeros(2,3,dtype=torch.double,device='cuda')
    with torch.no_grad():
        for role in ('approval','route'):
            for s,z,m,y,ctx,v,index,price in stream(role):
                residual = subtract(ctx,v)
                hi,lo = ridge.predict(ctx).unbind(1)
                row = dict(z=z,m=m,y=y,p=s['p0'],window=index,price=price)
                if role=='route':
                    for i,name in enumerate(('hi','lo')):
                        mu = ridge.coef[0].view(*ridge.shape)[i]
                        energies[i] += torch.stack([residual[name].square().sum(),(v[name]-mu).square().sum(),
                                                    (v['hi']-v['lo']).square().sum()])
                for name,head in heads.items():
                    row[name] = head(residual[name],s,dep,m)
                for mode in ('lo','wrong','alien'):
                    row['hi_'+mode] = heads['hi'](v[mode]-hi,s,dep,m)
                row['null'] = heads['hi'](torch.zeros_like(hi),s,dep,m)
                if torch.count_nonzero(row['null']):
                    raise ValueError('Nonzero null')
                chunks.append({k:v.cpu().numpy() for k,v in row.items()})
    data = {k:np.concatenate([r[k] for r in chunks]) for k in chunks[0]}
    if initial!=digest_state(task_state(net)) or not all(np.isfinite(v).all() for v in data.values()):
        raise RuntimeError('Primary drift or invalid values')
    src = np.array([prefix(n) for n in names['approval']+names['route']])
    with threadpool_limits(limits=1):
        result = summarize(data,sizes[2],src,seed)
    inputs = [Path(__file__),*(Path(__file__).with_name('ci26_'+k+'.py') for k in
              ('csr','native_read','csr_gate','dmrf','dmrf_trial','factor_bank','factor_strength','net_gate','transport'))]
    atomic(dest,dict(identity=meta['identity'],base=sha,tag=tag,calibration=dep['hash'],seed=seed,names=names,
        counts=counts,r2=(1-energies[:,0]/energies[:,1]).tolist(),energies=energies.tolist(),grad=grad,
        batch=batch,steps=sizes[0]//30,peak_reserved_mib=torch.cuda.max_memory_reserved()//2**20,
        seconds=time.monotonic()-clock,results=result,inputs={p.name:file_sha256(p) for p in inputs},
        scope='Train-side first-window probe only. Frozen primary already saw these images. '
              'No test, no second read or speed claim. Conditional bootstrap given donor assignment. '
              'Window site uses coarse input only; all control encodings are extra evaluation cost.'))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for k in ('root','dest'):
        parser.add_argument(k,type=Path)
    parser.add_argument('tag')
    parser.add_argument('--small',action='store_true')
    pilot(**vars(parser.parse_args()))
