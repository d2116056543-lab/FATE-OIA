"""Compare location gradients and conditional residuals at fixed training age and read cost."""
import argparse
import copy
import hashlib
import random
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from ci26_dmrf import Field, RidgeMap, context, detail_at, loss, split_cells
from ci26_factor_bank import GROUPS, OWNER, TARGET
from ci26_factor_strength import allocation
from ci26_gate_trial import score
from ci26_net_gate import evaluate_gate,fields,logit,standardize
from ci26_transport import snapshot
from fate_oia.engine.ci26_base import atomic,digest_state,file_sha256,loader,prefix,task_state,truth
from fate_oia.engine.ci26_deploy import metrics,views
from fate_oia.engine.ci26_learn import reader_splits
from fate_oia.models.ci26_policy import margin,start
from fate_oia.models.ci26_semantics import RAW_TO_GRAMMAR


def sample(ds,splits,meta,n,hold,approve,nuisance):
    ids,names = allocation(ds,splits,meta,n,hold,approve)
    roles = reader_splits(ds,splits,meta['config']['repair'])
    used = {prefix(s) for v in names.values() for s in v}
    available = [i for i in roles['proposal'] if prefix(ds.samples[i].file_name) not in used]
    ids['ridge'] = random.Random(meta['seed']+922).sample(available,nuisance)
    names['ridge'] = [ds.samples[i].file_name for i in ids['ridge']]
    if used & set(map(prefix,names['ridge'])):
        raise RuntimeError('Residual training overlap')
    return ids,names


def batch_data(net,dep,cpu,reader,proj):
    s = views(net,dict(image=cpu['image'].cuda()),dep,True)
    st = start(s)
    m = margin(s,st)
    if not torch.equal(m>=0,s['p0']>=s['tau']):
        raise ValueError('Cutoff mismatch')
    g = context(s,st['z'],proj)
    shell = split_cells(s['raw'],reader.center,reader.offset)
    return s,st['z'],m,g,shell


def prepare(s,m,cpu,reader):
    names = cpu['file_name']
    src = torch.as_tensor(np.unique([prefix(v) for v in names],return_inverse=True)[1],device=m.device)
    cost = (m[:,None,list(TARGET)]-m[None,:,list(TARGET)]).abs()
    cost.masked_fill_((src[:,None]==src[None,:])[...,None],torch.inf)
    if not torch.isfinite(cost.amin(1)).all():
        raise ValueError('Donor unavailable')
    salts = torch.tensor([int(hashlib.sha256(n.encode()).hexdigest()[:7],16) for n in names],device=m.device)
    prior = reader.priors[[j+4 for j in RAW_TO_GRAMMAR]]
    p = torch.stack([prior[a:b].amax(0) for a,b in GROUPS])
    q = torch.einsum('ksp,bpn->bksn',p,s['prior'])/p.sum(2).clamp_min(1)[None,:,:,None]
    hint = ((q+1.e-4).log()-(q.mean(-1,keepdim=True)+1.e-4).log()).clamp(-4,4)
    att = s['visual'].mean(1)
    return att/att.mean(1,keepdim=True).clamp_min(1.e-5),hint,salts,cost.argmin(1)


def pre_only(data,fit,rows):
    a = np.c_[np.ones(len(data['z'])),standardize(data['g'].astype(float),fit)]
    z,m = (data[k].astype(float) for k in ('z','m'))
    p = data['p']
    old = m[rows]>=0
    change = np.zeros_like(old)
    for j in range(25):
        w = logit(a[fit],data['y'][fit,j],z[fit,j],100.)
        d = (a[rows]@w).clip(-1.5,1.5)
        change[:,j] = ((m[rows,j]+d>=0)!=old[:,j]) & (p[rows,j]>0) & (p[rows,j]<1)
    return change


def summarize(data,order,nfit,key,seed):
    fit = np.arange(nfit)
    rows = np.arange(nfit,len(order))
    y = data['y'].astype(bool)
    src = np.array([prefix(s) for s in order])
    old = data['m'][rows]>=0
    x = fields(data,key,np.array(TARGET),np.array(OWNER))
    # Both the first request and its local approval compare to a shell-only control.
    x['pre'][...,4] = data[key+'_address'][:,np.r_[np.arange(6),OWNER],0]
    changes,routes = evaluate_gate(x,fit,rows,y[fit],src)
    stats,ci = score(changes,y[rows],old,src[rows],seed)
    pure = pre_only(data,fit,rows)
    raw = x['post']['live'][rows,:,0]
    j = x['labels']
    sign = 2.*y[rows][:,j]-1.
    error = old[:,j]!=y[rows][:,j]
    energy = data[key+'_address'][rows,:,1]
    def auc(y,s):
        return float(roc_auc_score(y,s)) if 0<y.sum()<len(y) else None
    rank = [auc(error[:,k],energy[:,k]) for k in range(6)]
    effect = {}
    for mode in ('zero','sham','donor','swap','pool'):
        gap = sign*(raw if mode=='zero' else raw-x['post'][mode][rows,:,0])
        rec = {}
        for k,sl in [('action',slice(6)),('reason',slice(6,None))]:
            v = gap[:,sl]
            for label,mask in [('all',np.ones_like(error)),('error',error),('miss',error&y[rows][:,j]),
                               ('correct',~error)]:
                sel = v[mask[:,sl]]
                rec[k+'_'+label] = [int(len(sel)),float(sel.mean()) if len(sel) else None]
        effect[mode] = rec
    print('EFFECT',key,[(k,v['action_all'],v['reason_all']) for k,v in effect.items()],flush=True)
    return dict(scores=stats,routes=routes,intervals=ci,effects=effect,energy_error_auc=rank,
                primary_only=metrics(y[rows],old^pure))


def run(root,dest,tag,train_n,hold,approve,nuisance,batch):
    if (dest.exists() or root.resolve() in dest.resolve().parents or min(train_n,hold,approve,nuisance)<1
            or batch<2 or 30%batch or train_n%30 or any(k%batch for k in (hold,approve,nuisance))):
        raise ValueError('Choose a fresh report and full batches')
    meta,sha,cfg,ds,splits,net,dep = snapshot(root,tag)
    seed = meta['seed']
    initial = digest_state(task_state(net))
    reader = net.foundation.trunk.acquisition.reader
    ids,names = sample(ds,splits,meta,train_n,hold,approve,nuisance)
    torch.manual_seed(seed+415)
    projection = torch.linalg.qr(torch.randn(384,12)).Q.cuda()
    ridge = RidgeMap()
    def stream(roles):
        seq = sum((ids[k] for k in roles),[])
        expected = sum((names[k] for k in roles),[])
        used = 0
        for cpu in loader(ds,seq,cfg,batch,0,seed):
            if list(cpu['file_name'])!=expected[used:used+batch]:
                raise ValueError('Order drift')
            used += batch
            yield cpu,batch_data(net,dep,cpu,reader,projection)
            if used%300==0 or used==len(seq):
                print('DMRF',roles[0],used,torch.cuda.max_memory_reserved()//2**20,flush=True)
        if used!=len(seq):
            raise ValueError('Short input')
    for _,(s,z,m,g,shell) in stream(['ridge']):
        grid = reader.center[None,:,None].expand(batch,-1,-1)
        center = detail_at(s['raw'],grid,reader.offset).squeeze(2)
        ridge.add(g,torch.stack([shell,center],1))
    ridge.solve()
    model = Field()
    banks = torch.nn.ModuleDict({k:copy.deepcopy(model) for k in ('no_residual','fixed_query','full')}).cuda()
    opt = torch.optim.AdamW(banks.parameters(),lr=.001,weight_decay=.01)
    grad = {k:[] for k in banks}
    def forward(cpu,x):
        s,z,m,g,shell = x
        outer_hat,center_hat = ridge.predict(g).unbind(1)
        info = prepare(s,m,cpu,reader)
        for k,bank in banks.items():
            outer,mu = (shell,torch.zeros_like(center_hat)) if k=='no_residual' else (shell-outer_hat,center_hat)
            yield k,bank(s,dep,reader,outer,mu,*info,ste=k!='fixed_query')
    opt.zero_grad(set_to_none=True)
    traces = {}
    for t,(cpu,x) in enumerate(stream(['proposal'])):
        y = truth(cpu).float().cuda()
        for k,(out,_,_) in forward(cpu,x):
            a,b = loss(out,y,x[1],x[2])
            if t==0:
                def derivative(i):
                    v = torch.autograd.grad(a[i]+b[i],banks[k].query,retain_graph=True,allow_unused=True)[0]
                    return float(v.norm()) if v is not None else 0.
                traces[k] = [derivative(0),derivative(1)]
                if any((v>0)!=(k!='fixed_query') for v in traces[k]):
                    raise AssertionError('Query path disagrees with ablation')
            ((a+b).mean()*(batch/30)).backward()
        if (t+1)*batch%30==0:
            for k,bank in banks.items():
                norm = torch.nn.utils.clip_grad_norm_(bank.parameters(),1.,error_if_nonfinite=True)
                grad[k].append(float(norm))
            opt.step()
            opt.zero_grad(set_to_none=True)
    print('DMRF GRADIENTS',traces,flush=True)
    banks.eval()
    chunks = []
    rs = torch.zeros(3,dtype=torch.float64,device='cuda')
    with torch.no_grad():
        for cpu,x in stream(['approval','route']):
            s,z,m,g,shell = x
            row = dict(y=truth(cpu),m=m,z=z,p=s['p0'],g=g)
            pred = ridge.predict(g)[:,1]
            grid = reader.center[None,:,None].expand(batch,-1,-1)
            v = detail_at(s['raw'],grid,reader.offset).squeeze(2)
            ref = ridge.coef[0].view(*ridge.shape)[1]
            rs += torch.stack([(v-pred).square().sum(),(v-ref).square().sum(),v.square().sum()])
            for k,(out,cells,meta_addr) in forward(cpu,x):
                row[k+'_address'] = meta_addr
                row[k+'_cells'] = cells
                for mode,d in out.items():
                    key = k+'_'+mode+'_'
                    row[key+'a'],row[key+'r'] = d[:,:6],d[:,6:]
                    # No true group label or classifier is used for choosing a location.
                    row[key+'g'] = torch.zeros_like(d[:,:6])
            chunks.append({k:v.cpu().numpy() for k,v in row.items()})
    if initial!=digest_state(task_state(net)):
        raise RuntimeError('Primary weights changed')
    data = {k:np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    if not all(np.isfinite(v).all() for v in data.values()):
        raise ValueError('Nonfinite outputs')
    with threadpool_limits(limits=1):
        results = {k:summarize(data,names['approval']+names['route'],approve,k,seed) for k in banks}
    inputs = [Path(__file__),*(Path(__file__).with_name('ci26_'+k+'.py') for k in
              ('dmrf','factor_bank','factor_strength','net_gate','gate_trial','transport','locus_trial'))]
    atomic(dest,dict(identity=meta['identity'],base=sha,tag=tag,seed=seed,names=names,calibration=dep['hash'],
        batch=batch,steps=train_n//30,query_gradients=traces,gradient_norm=grad,results=results,
        center_r2=float(1-rs[0]/rs[1]),ridge_n=ridge.n,inputs={p.name:file_sha256(p) for p in inputs},
        scope='Training RGB only, frozen primary saw all. First read diagnostic, no deployment speed claim. '
              'Six address probes, conditional OOF gate, action/reason approval independent. '
              'Original = fixed shell-based address priority, not FCPA. Pre = shell-only recalibration. '
              'Primary-only uses four projected nodes and initial action scores; may edit all labels. '
              'Controls fix request but recompute approval. Effect scores are all-candidate signed logit '
              'contrasts; counts are add good/bad then remove good/bad. Conditional intervals only.'))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('root','dest'):
        p.add_argument(k,type=Path)
    p.add_argument('tag')
    for k,n in (('train_n',3000),('hold',1500),('approve',3000),('nuisance',1002),('batch',6)):
        p.add_argument('--'+k,type=int,default=n)
    run(**vars(p.parse_args()))
