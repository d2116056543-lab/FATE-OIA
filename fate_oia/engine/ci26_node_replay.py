"""Source-split node intervention. Fit on train RGB; replay on test only after export."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from fate_oia.engine.ci26_anchor import source_folds
from fate_oia.engine.ci26_base import atomic, file_sha256, loader, object_sha256, prefix, replay, truth
from fate_oia.engine.ci26_bench import setup
from fate_oia.engine.ci26_compare import score
from fate_oia.engine.ci26_defer import decide
from fate_oia.engine.ci26_deploy import metrics, views
from fate_oia.engine.ci26_eval import paired
from fate_oia.engine.ci26_infer import restore
from fate_oia.engine.ci26_learn import reader_splits
from fate_oia.engine.ci26_node_fit import learn, partition
from fate_oia.engine.ci26_polar_probe import statistics, fit
from fate_oia.engine.ci26_prefix import groups, summarize
from fate_oia.models.ci26_innovation import NodeInnovation, node_context


def stream(ds,ids,cfg,seed,model,dep,label):
    pos = 0
    for batch in loader(ds,ids,cfg,15,3,seed):
        names = list(batch['file_name'])
        if names!=[ds.samples[i].file_name for i in ids[pos:pos+len(names)]]:
            raise ValueError('Image order mismatch')
        pos += len(names)
        s = views(model,dict(image=batch['image'].cuda()),dep,True)
        yield s,truth(batch),names
        del s
        if pos%750==0 or pos==len(ids):
            print('NODE',label,pos,len(ids),flush=True)
    if pos!=len(ids):
        raise ValueError('Incomplete '+label)


def train_head(data,policy,minimum):
    stats = {}
    for s,y,_ in data('proposal'):
        m,c = node_context(policy,s)
        terms = statistics(c,y.to(m.device),dict(nodes=s['nodes']),.2+torch.exp(-m.abs()))
        for k,z in terms.items():
            if k in stats:
                stats[k].add_(z)
            else:
                stats[k] = z
    direction = fit(stats)['nodes']
    rows,names = [],[]
    for s,y,files in data('approval'):
        m,c = node_context(policy,s)
        value = (s['nodes']*direction).sum(-1)
        rows.append([t.cpu().numpy() for t in (c,value,m,y)])
        names.extend(files)
    arrays = [np.concatenate(parts) for parts in zip(*rows)]
    weights,report = learn(*arrays,source_folds(names),min_support=minimum)
    w = {k:torch.as_tensor(v,dtype=torch.bool if k=='gate' else torch.float32) for k,v in weights.items()}
    w['direction'] = direction.cpu()
    if not all(torch.isfinite(x).all() for x in w.values()):
        raise ValueError('Non-finite node weights')
    return w,report


def arms(s,policy,ref,head,read=True):
    base = head(s,policy,'off')
    if not all(torch.equal(base[k],s[k]) for k in ('original','p0')):
        raise AssertionError('Disabled control changed the starting state')
    changed = head(s,policy)
    out = dict(orig=s['p0'],node=changed['p0'],reverse=head(s,policy,'reverse')['p0'],
               ungated=head(s,policy,'ungated')['p0'])
    if read:
        for name,state in [('reader',s),('node_reader',changed)]:
            live,(first,_) = policy(state,ref)
            deferred,_ = decide(policy,state,ref,first)
            out[name] = live['p']
            out[name+'_defer'] = deferred['p']
            out[name+'_cost'] = live['spent']
            out[name+'_defer_cost'] = deferred['spent']
    return out


def detail(y,a,b):
    change = dict()
    for name,x in [('added',~a&b),('removed',a&~b)]:
        change[name] = dict(right=(x&(b==y)).sum(0).tolist(),wrong=(x&(b!=y)).sum(0).tolist())
    return dict(**score(y,a,b),**change)


def report(data,names,train,tau,full):
    y = data['y'].astype(bool)
    src,related = groups(names,train) if full else (np.asarray(list(map(prefix,names))),None)
    preds,counts = {},{}
    for k,z in data.items():
        if k=='y':
            continue
        if k.endswith('_cost'):
            if not np.isin(z,[0,1,2]).all():
                raise ValueError('Invalid purchase count')
            counts[k[:-5]] = np.bincount(z,minlength=3).tolist()
        else:
            if z.shape!=y.shape or not np.isfinite(z).all() or not ((z>=0)&(z<=1)).all():
                raise ValueError('Bad prediction '+k)
            preds[k] = z>=tau
    details = {}
    tail = np.array([5,6,9,11,12,14])+4
    for k,p in preds.items():
        row = metrics(y,p)
        row['rare_macro'] = float(np.array(row['per_class'])[tail].mean())
        row['rare_TP_FP_FN'] = [int(np.array(row[v])[tail].sum()) for v in ('TP','FP','FN')]
        if full:
            row['source'] = {g:summarize(y[mask],preds['orig'][mask],p[mask])
                             for g,mask in [('same',related),('new',~related)]}
        details[k] = row
    comparisons = {'node':['orig','reverse','ungated']}
    if full:
        comparisons.update(node_reader=['orig','node','reader'],
                           node_reader_defer=['orig','node','reader_defer','node_reader'])
    effects,tests = {},{}
    for target,controls in comparisons.items():
        effects[target] = {k:detail(y,preds[k],preds[target]) for k in controls}
        tests[target] = paired(y,dict(live=preds[target],**{k:preds[k] for k in controls}),src,5000,24251)
    return dict(n=len(names),order=object_sha256(names),metrics=details,changes=effects,paired=tests,reads=counts)


def verify(root,source,names,data,tau):
    if len(names)!=4572 or len(set(names))!=4572:
        raise ValueError('Incomplete test split')
    with np.load(source/'test/audit_best.npz',allow_pickle=False) as ref:
        for key,value in [('orig',data['orig']),('y',data['y']),('names',names),('tau',tau)]:
            if not np.array_equal(ref[key],value):
                raise ValueError('Invalid reference: '+key)
    with np.load(root/'test/audit_best.npz',allow_pickle=False) as ref:
        n = len(ref['names'])
        if not n or not np.array_equal(ref['names'],names[:n]) or not np.array_equal(ref['p'],data['reader'][:n]):
            raise ValueError('Pilot policy mismatch')
    return n


@torch.no_grad()
def run(root,source,dest):
    if dest.exists() or any(r.resolve() in dest.resolve().parents for r in (root,source)):
        raise ValueError('Use a fresh audit directory')
    meta = json.loads((root/'manifest.json').read_bytes())
    if not meta['smoke'] or not meta['config']['repair'].get('reserve'):
        raise ValueError('Requires a reserve pilot with unused sources')
    if file_sha256(source/'best_base.pth')!=meta['reader_reference']['base_sha']:
        raise ValueError('Wrong base')
    cfg,ds,test,splits,_ = setup(replay.load_config('configs/vetra_ci26.yaml'))
    train = [x.file_name for x in ds.samples]
    actual = json.loads((root/'reader_split.json').read_bytes())['names']
    roles = partition(train,reader_splits(ds,splits,meta['config']['repair']),actual)
    model,policy,dep = restore(root/'deployment.pth')
    if not policy.reserve or not policy.navigation_ready.item() or len(train)!=16082:
        raise ValueError('Unexpected policy or data')
    ident = dict(model=file_sha256(root/'deployment.pth'),
                 roles={k:dict(n=len(ids),sha=object_sha256([train[i] for i in ids])) for k,ids in roles.items()})
    print('NODE_START',ident,flush=True)
    def data(role):
        return stream(ds,roles[role],cfg,meta['seed'],model,dep,role)
    with threadpool_limits(limits=1):
        w,diag = train_head(data,policy,meta['config']['min_support'])
    atomic(dest/'head.pth',dict(**ident,weights=w))
    atomic(dest/'fit.json',dict(**ident,**diag))
    state = torch.load(dest/'head.pth',map_location='cpu',weights_only=True)
    if state['model']!=ident['model'] or any(not torch.equal(z,state['weights'][k]) for k,z in w.items()):
        raise ValueError('Head export did not round-trip')
    head = NodeInnovation(state['weights']).cuda().eval()
    tau = dep['tau'].cpu().numpy()
    for label in ('route','test'):
        full = label=='test'
        ld = stream(test,list(range(len(test))),cfg,meta['seed'],model,dep,label) if full else data(label)
        rows,names = [],[]
        for s,y,files in ld:
            row = arms(s,policy,dep['ref'],head,full)
            rows.append({k:v.cpu().numpy() for k,v in dict(row,y=y.bool()).items()})
            names.extend(files)
        table = {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
        replayed = verify(root,source,names,table,tau) if full else 0
        with threadpool_limits(limits=1):
            out = report(table,names,train,tau,full)
        out.update(**ident,replayed=replayed,head=file_sha256(dest/'head.pth'),
                   scope='Train-only direction, scale and gate; frozen base saw all train images. '
                         'Node has no additional local read. Test-selected internal development.')
        atomic(dest/(label+'.json'),out)
        print('NODE_RESULT',label,{k:(v['Act_mF1'],v['Exp_mF1']) for k,v in out['metrics'].items()},flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for name in ('root','source','dest'):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    run(args.root,args.source,args.dest)
