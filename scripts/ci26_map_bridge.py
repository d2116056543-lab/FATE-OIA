"""Intervene on the map alone; cross the acquired locations and their interpretation."""
import argparse
import hashlib
from pathlib import Path
import random

import numpy as np


def crossed_gain(z, y, old, new_site, new_context, both):
    def gain(d):
        return np.logaddexp(0,z)-np.logaddexp(0,z+d)+y*d
    a,b,c,d = map(gain,(old,new_site,new_context,both))
    site = .5*((b-a)+(d-c))
    context = .5*((c-a)+(d-b))
    if not np.isfinite(site+context).all() or not np.allclose(site+context,d-a,rtol=0,atol=1.e-12):
        raise ValueError('Bridge decomposition failed')
    return dict(old=a,both=d,site=site,context=context,total=d-a,interaction=d-c-b+a)


def source_intervals(effects,mask,groups,seed,reps=2000):
    _,i = np.unique(groups,return_inverse=True)
    n = int(i.max()+1)
    count = np.bincount(i,weights=mask.sum(1),minlength=n)
    if count.sum()==0:
        return {}
    values = np.array([np.bincount(i,weights=(v*mask).sum(1),minlength=n) for v in effects.values()]).T
    rng = np.random.default_rng(seed)
    samples = []
    for j in range(0,reps,64):
        w = rng.multinomial(n,np.full(n,1/n),size=min(64,reps-j))
        denom = w@count
        ok = denom>0
        samples.append((w[ok]@values)/denom[ok,None])
    limits = np.quantile(np.concatenate(samples),[.0125,.9875],axis=0).T
    return {k:dict(mean=float(v/count.sum()),ci975=ci.tolist())
            for k,v,ci in zip(effects,values.sum(0),limits)}


def summarize(data,tau,groups,seed):
    from ci26_calibration_cross import locked_pairs,stats
    from fate_oia.engine.ci26_deploy import metrics,NAMES
    p,z,y = (data[k] for k in ('p','z','y'))
    y = y.astype(bool)
    m = z-np.log(tau/(1-tau))
    fold = np.array([hashlib.sha256(v.encode()).digest()[0]%2==0 for v in groups])
    out = {}
    for tag in ('fy','wrong'):
        edits = [data[k] for k in ('old',tag+'_site',tag+'_context',tag+'_both')]
        effects = crossed_gain(z,y,*edits)
        effects['vs_sham'] = effects['both']-crossed_gain(z,y,*([data[tag+'_sham']]*4))['old']
        changed = data[tag+'_changed'].astype(bool)
        if np.any(np.abs(effects['site'][~changed])>1.e-6):
            raise AssertionError('A site intervention changed an identical observation')
        report = {}
        for name,sl in [('act',slice(4)),('exp',slice(4,None))]:
            part = {k:v[:,sl] for k,v in effects.items()}
            near = np.abs(m[:,sl])<=1.5
            scopes = dict(all=np.ones_like(near),changed=changed[:,sl],near_changed=near&changed[:,sl])
            report[name] = {k:dict(n=int(mask.sum()),gain=source_intervals(part,mask,groups,seed))
                            for k,mask in scopes.items()}
            pairs = locked_pairs(m[:,sl],groups,fold)
            for key,d in zip(('before','after','sham'),(edits[0],edits[-1],data[tag+'_sham'])):
                report[name][key] = stats(y[:,sl],z[:,sl],p[:,sl],tau[sl],d[:,sl],pairs)
        for key,d in [('no_read',np.zeros_like(p)),('before',edits[0]),('after',edits[-1]),('sham',data[tag+'_sham'])]:
            move = np.where(data['asked'].astype(bool),d,0.)
            b = np.where(move==0,p>=tau,m+move>=0)
            score = metrics(y,b)
            report[key] = {k:score[k] for k in NAMES}
            report[key]['counts'] = {k:score[k] for k in ('TP','FP','FN')}
        out[tag] = report
    return out


def read_batch(net,heads,dep,cpu):
    import torch
    from ci26_joint_check import guided,observe
    from ci26_locus_trial import matched,two_reads
    from fate_oia.engine.ci26_base import truth
    from fate_oia.engine.ci26_deploy import views
    from fate_oia.models.ci26_scene import coarse,start
    policy = net.foundation.trunk.acquisition
    s = views(net,dict(image=cpu['image'].cuda()),dep,True)
    st = start(s)
    ins = guided(policy,s,st,0)
    obs = observe(policy,s,st,0,ins)
    diag = lambda rec: rec['proposal'].diagonal(dim1=1,dim2=2)
    salts = torch.tensor([int(hashlib.sha256(v.encode()).hexdigest()[:7],16) for v in cpu['file_name']],device='cuda')
    row = dict(old=diag(obs),z=st['z'],p=st['p'],y=truth(cpu),asked=two_reads(ins['margin']))
    # Keep the predicate probabilities, role maps, label maps, scores and hidden state fixed.
    with torch.autocast('cuda',dtype=torch.bfloat16):
        x = s['raw'].clone()
        first,_,regions,_ = net.foundation.ego(x[:,0])
        x[:,0] = first
        ref = net.foundation.predicate_head(x,regions)
        maps = {k:heads[k](x,regions)['predicate_attention'] for k in ('fy','wrong')}
    def prior(p):
        return coarse(p.float())*ref['predicate_probs'].float()[...,None]*3600
    torch.testing.assert_close(prior(ref['predicate_attention']),s['prior'],rtol=0,atol=0)
    for key,attn in maps.items():
        updated = dict(s,prior=prior(attn))
        new = guided(policy,updated,st,0)
        for k in ('question','permission','partner','op','legal','query'):
            if not torch.equal(ins[k],new[k]):
                raise AssertionError('Uncontrolled change: '+k)
        live = observe(policy,updated,st,0,new)
        cells,sites = matched(new['centers'],new['sites'],policy.reader.center,salts)
        sham = policy.reader.purchase(s,cells,new['op'],new['legal'],sites=sites)
        row[key+'_site'] = diag(observe(policy,s,st,0,ins,live['values']))
        row[key+'_context'] = diag(observe(policy,updated,st,0,new,obs['values']))
        row[key+'_both'] = diag(live)
        row[key+'_sham'] = diag(observe(policy,updated,st,0,new,sham))
        row[key+'_changed'] = (new['sites']!=ins['sites']).any(-1)
    return {k:v.detach().double().cpu().numpy() for k,v in row.items()}


def run(root,dest,tag,train,hold,batch):
    import torch
    from threadpoolctl import threadpool_limits
    from ci26_map_repair import batches,adapt,snapshot
    from fate_oia.engine.ci26_base import atomic,loader,replay,prefix,digest_state,task_state,file_sha256
    from fate_oia.engine.ci26_learn import reader_splits
    if (dest.exists() or root.resolve() in dest.resolve().parents or min(train,hold,batch)<1
            or train%30 or hold%30 or 30%batch):
        raise ValueError('Need new external report and full batches')
    m,sha,cfg,ds,splits,net,dep = snapshot(root,tag)
    before = digest_state(task_state(net))
    seed = m['seed']
    builder = replay.AIEStructuredEvidenceBuilder(cfg['primary']['scene_predicates'],cfg['data']['bdd100k_root'])
    if builder.names!=net.foundation.predicate_head.names:
        raise ValueError('Predicate order changed')
    roles = reader_splits(ds,splits,m['config']['repair'])
    rng = random.Random(seed+1193)
    fit,valid = rng.sample(roles['proposal'],train),rng.sample(roles['route'],hold)
    heads,trace,train_names = adapt(net,batches(ds,fit,cfg,seed,batch,builder),cfg['training']['lr_primary'])
    names,rows = [],[]
    with torch.no_grad():
        for cpu in loader(ds,valid,cfg,batch,0,seed):
            rows.append(read_batch(net,heads,dep,cpu))
            names.extend(cpu['file_name'])
            if len(names)%150==0:
                print('BRIDGE',len(names),torch.cuda.max_memory_reserved()//2**20,flush=True)
    for ids,loaded in ((fit,train_names),(valid,names)):
        if loaded!=[ds.samples[i].file_name for i in ids]:
            raise ValueError('Input order drift')
    groups = np.asarray([prefix(n) for n in names])
    if set(groups)&set(map(prefix,train_names)) or digest_state(task_state(net))!=before:
        raise ValueError('Source collision or changed base model')
    data = {k:np.concatenate([a[k] for a in rows]) for k in rows[0]}
    with threadpool_limits(limits=1):
        report = summarize(data,dep['tau'].cpu().numpy(),groups,seed)
    for k,r in report.items():
        print(k,[(t,r[t]['near_changed']['n'],r[t]['near_changed']['gain'].get('site')) for t in ('act','exp')],flush=True)
    deps = [Path(__file__),*(Path(__file__).with_name('ci26_'+k+'.py') for k in
            ('map_repair','support_trial','transport','locus_trial','calibration_cross','joint_check'))]
    atomic(dest,dict(base=sha,tag=tag,identity=m['identity'],calibration=dep['hash'],train=train_names,hold=names,
            trace=trace,batch=batch,inputs={p.name:file_sha256(p) for p in deps},result=report,
            scope='Training RGB only. Base saw these rows. Intervene only on spatial prior. Frozen initial scores. '
            'Crossed BCE gains on all focal questions, not approvals. F1 uses one closest candidate per task '
            'at most within 1.5, no learned stop. No test selection. Source resampling is exploratory.'))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('tag')
    for k,n in (('train',1500),('hold',1500),('batch',6)):
        p.add_argument('--'+k,type=int,default=n)
    run(**vars(p.parse_args()))
