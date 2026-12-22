"""Controlled, no-cache single-frame pilot of content-conditioned boundary writes."""
import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from ci26_bpr import continue_value, fit_and_score
from ci26_net_gate import ref, utility
from ci26_reopen import load_policy
from ci26_selection_trial import training_ids
from ci26_transport import snapshot
from fate_oia.engine.ci26_audit import matched_centers
from fate_oia.engine.ci26_base import atomic,digest_state,file_sha256,loader,prefix,replay,task_state,truth
from fate_oia.engine.ci26_deploy import NAMES,metrics,views
from fate_oia.engine.ci26_eval import save_table
from fate_oia.engine.ci26_learn import reader_splits
from fate_oia.models.ci26_policy import choose,margin,start


def pick(pol,s,state,t,prior=None):
    # Rank only observable fields. The second request cannot re-use either first pole
    # or either first grant; do not count a different operator at the same place.
    m = margin(s,state)
    q = pol.menu(s,state,t)
    j,k = q['question'],q['partner']
    a,r = torch.minimum(j,k),torch.maximum(j,k)
    ok = (k>=0) & (a<4) & (r>=4) & (q['op']==0) & q['legal'] & (q['overlap']==0)
    if prior is not None:
        ok &= (a!=prior[:,:1]) & (r!=prior[:,1:])
    da,dr = m.gather(1,a.clamp_min(0)).abs(),m.gather(1,r).abs()
    # A fixed, label-free pairing rule isolates the writer from a learned route preference.
    value = torch.exp(-da)+torch.exp(-dr)+.1*q['address_logp'].mean(-1).tanh()
    valid = ok.any(-1)
    if not t and not valid.all():
        raise ValueError('Missing initial question')
    ix = value.masked_fill(~ok,-torch.inf).argmax(-1)
    ins = choose(q,ix)
    ins['legal'] = valid[:,None]
    labels = torch.cat((ins['question'],ins['partner']),1).sort(1).values
    if not ins['permission'][:,0].gather(1,labels).all():
        raise ValueError('Invalid shared evidence')
    return ins,labels


def observe(pol,s,state,t,ins,labels):
    ok = ins['legal']
    actual = pol.observe(s,state,t,ins,ok)
    centers = ins['centers'][:,0]
    moved,valid = matched_centers(centers,centers)
    if not valid.all():
        raise ValueError('No matched sham')
    sites = pol.reader.center[moved[:,None]]+ins['sites']-pol.reader.center[ins['centers']]
    content = pol.reader.purchase(s,moved[:,None],ins['op'],ok,sites=sites)
    def arm(x):
        d = x['proposal'][:,0].gather(1,labels)
        return torch.cat((x['content'][:,0],d),1)
    wrong = pol.observe(s,state,t,ins,ok,values=content)
    neg = pol.observe(s,state,t,ins,ok,values=actual['values'].flip(2))
    raw = pol.observe(s,state,t,ins,ok,mode='unconditional',values=actual['values'])
    result = dict(labels=labels,sites=ins['sites'][:,0],centers=centers,valid=valid & ok[:,0],
                  prior=actual['proposal'][:,0].gather(1,labels),live=arm(actual),
                  negative=arm(neg),plain=arm(raw),sham=arm(wrong))
    return result,actual


@torch.no_grad()
def collect(net,dep,pol,cfg,ds,ids,batch,seed,mode):
    begin = time.monotonic()
    names,records = [],[]
    for cpu in loader(ds,ids,cfg,batch,0,seed):
        names.extend(cpu['file_name'])
        s = views(net,dict(image=cpu['image'].cuda()),dep,True)
        st = start(s)
        if not torch.equal(margin(s,st)>=0,s['p0']>=s['tau']):
            raise RuntimeError('Changed decision boundary')
        _,paid,_ = pol.select(s,st,0,dep['ref'])
        ins,first = pick(pol,s,st,0)
        one,obs = observe(pol,s,st,0,ins,first)
        nxt = pol.advance(st,ins,obs,dict(z=st['z'][:,None],p=st['p'][:,None]))
        second,other = pick(pol,s,nxt,1,first)
        another,_ = observe(pol,s,nxt,1,second,other)
        silent = dict(nxt,h=torch.zeros_like(nxt['h']))
        alt,pair = pick(pol,s,silent,1,first)
        fixed = dict(pol.rebind(s,nxt,1,alt),legal=alt['legal'])
        silent_address,_ = observe(pol,s,nxt,1,fixed,pair)
        row = dict(z=st['z'],m=margin(s,st),p=s['p0'],active=paid)
        if mode!='test':
            row['target'] = truth(cpu).bool()
        for code,part in [('a',one),('b',another),('c',silent_address)]:
            row.update({code+'_'+k:v for k,v in part.items()})
        records.append({k:v.cpu().numpy() for k,v in row.items()})
        del s,st,obs,nxt,silent,row
        if len(names)%300==0 or len(names)==len(ids):
            print('BPR',mode,len(names),round(time.monotonic()-begin,1),torch.cuda.max_memory_reserved()//2**20,flush=True)
    rows = {k:np.concatenate([r[k] for r in records]) for k in records[0]}
    if (names!=[ds.samples[i].file_name for i in ids] or len(set(names))!=len(names)
            or not all(np.isfinite(v).all() for v in rows.values())):
        raise ValueError('Invalid coverage or nonfinite data')
    return rows,names


def part(data,key):
    return dict(m=data['m'],z=data['z'],**{k[2:]:v for k,v in data.items() if k.startswith(key+'_')})


def benefit(fit_y,fit_old,observed,old,flip):
    f,den = ref(fit_y,fit_old)
    delta = utility(f,den,old,observed.astype(float))*flip
    return (delta[:,:4].mean(1)+delta[:,4:].mean(1))*len(fit_y)


def evaluate(data,y,groups,fit,rows):
    if len(set(groups[fit])&set(groups[rows])) or not np.array_equal(fit,np.arange(len(y))):
        raise ValueError('Outside fit labels are forbidden')
    old = data['m']>=0
    a,b,c = [part(data,k) for k in 'abc']
    # No second observation, instruction or score can enter this stop decision.
    pre = np.c_[data['m'].clip(-4,4),np.eye(25)[a['labels']].reshape(len(old),-1)]
    hist = np.c_[pre,a['live'],a['prior'],abs(a['prior'])]
    reward = np.full(len(fit),np.nan)
    for tr,val in GroupKFold(5).split(fit,groups=groups[fit]):
        d = fit_and_score(b,tr,val,y[tr],groups)
        reward[val] = benefit(y[tr],old[tr],y[val],old[val],d['live'])
    value = continue_value(hist[fit],hist[rows],reward)
    silent = continue_value(pre[fit],pre[rows],reward)
    # A common support for comparing the actual address with the silent address.
    valid = b['valid'][rows]&c['valid'][rows]
    go = (value>.0025)&valid
    pre_go = (silent>.0025)&valid
    first,info = fit_and_score(a,fit,rows,y,groups,True)
    second,more = fit_and_score(b,fit,rows,y,groups,True)
    no_hist = dict(b,**{k:np.concatenate([b[k][fit],c[k][rows]]) for k in b})
    changed = fit_and_score(no_hist,fit,np.arange(len(fit),len(fit)+len(rows)),y,
                            np.r_[groups[fit],groups[rows]])
    arms = dict(initial=np.zeros_like(old[rows]))
    active = data['active'][rows]
    for k in first:
        arms['one_'+k] = first[k]
        arms['matched_'+k] = first[k] & active[:,None]
        arms['two_'+k] = first[k] | (valid[:,None]&second[k])
    arms['dynamic'] = first['live'] | (go[:,None]&second['live'])
    arms['preplan'] = first['live'] | (pre_go[:,None]&second['live'])
    arms['silent_sites'] = first['live'] | (go[:,None]&changed['live'])
    arms['all_silent_sites'] = first['live'] | (valid[:,None]&changed['live'])
    arms['second_sham'] = first['live'] | (go[:,None]&second['sham'])
    saved = dict(go=go,eligible=valid,active=active,value=value,preplan=pre_go,pre_value=silent,
                 oof_gain=reward,**{'first_'+k:v for k,v in info.items()},**{'second_'+k:v for k,v in more.items()})
    for code in 'abc':
        for k in ('labels','sites','centers','valid'):
            saved[code+'_'+k] = data[code+'_'+k][rows]
    return arms,saved


def run(root,pilot,dest,smoke=False):
    if (dest.exists() or dest.with_suffix('.npz').exists() or dest.suffix!='.json'
            or dest.resolve().parent!=root.resolve().parent):
        raise ValueError('Fresh external report required')
    torch.cuda.set_per_process_memory_fraction(.265)
    tag = 'base_avg04_08'
    top = root/'test'/(tag+'.npz')
    meta,sha,cfg,ds,splits,net,dep = snapshot(root,tag)
    if (file_sha256(top)!='845eb23475d04ce3dff17be869723064bdea7d583fba790db4c913283415767d'
            or sha!='06bda0e27b6a2d2e63d476ef766f8534c55202806353ac49056b429dbe639cbe'):
        raise ValueError('Wrong initial anchor')
    pol,record = load_policy(pilot,meta,net,cfg,sha,dep)
    if record['policy']!='1ef1271e866af25fad972c6a5ad8bb1474905a2528534e751cb0f48e28973f79':
        raise ValueError('Wrong pilot')
    locked = digest_state(task_state(net))
    seed = meta['seed']
    test = replay.make_dataset(cfg,'test')
    roles = reader_splits(ds,splits,meta['config']['repair'])
    n,h,t = (450,60,60) if smoke else (3600,1500,4572)
    ids = training_ids(ds,test,roles,seed,n)
    banned = {prefix(ds.samples[i].file_name) for i in ids}|{prefix(s.file_name) for s in test.samples}
    extra = [i for i in splits['B'] if prefix(ds.samples[i].file_name) not in banned]
    hold = random.Random(seed+3217).sample(extra,h)
    train,names = collect(net,dep,pol,cfg,ds,ids,15,seed,'fit')
    check,hn = collect(net,dep,pol,cfg,ds,hold,15,seed,'check')
    probe,tn = collect(net,dep,pol,cfg,test,list(range(t)),15,seed,'test')
    if digest_state(task_state(net))!=locked or digest_state(pol.state_dict())!=record['policy']:
        raise RuntimeError('Frozen model changed')
    y,hy = train.pop('target'),check.pop('target')
    def gate(obs,outnames):
        table = {k:np.concatenate((train[k],obs[k])) for k in train}
        groups = np.array([prefix(s) for s in names+outnames])
        return evaluate(table,y,groups,np.arange(n),np.arange(n,len(groups)))
    with threadpool_limits(limits=1):
        arm,info = gate(probe,tn)
        h_arm,h_info = gate(check,hn)
    # Test truth is opened only after deciding all arms including counterfactuals.
    with np.load(top,allow_pickle=False) as d, np.load(pilot/'test/paired_all.npz',allow_pickle=False) as q:
        np.testing.assert_array_equal(d['names'][:t],tn)
        np.testing.assert_array_equal(d['p'][:t],probe['p'])
        np.testing.assert_array_equal(q['spent'][:t]>0,info['active'])
        base,ty = d['b'][:t],d['y'][:t]
    np.testing.assert_array_equal(base,probe['m']>=0)
    scores = {k:metrics(ty,base^v) for k,v in arm.items()}
    verify = {k:metrics(hy,(check['m']>=0)^v) for k,v in h_arm.items()}
    for k in ('initial','matched_live','one_live','one_pre','one_sham','one_alien','dynamic','preplan','two_live','two_sham'):
        print(k,[round(scores[k][j],6) for j in NAMES],flush=True)
    dest_np = dest.with_suffix('.npz')
    save_table(dest_np,dict(names=tn,held_names=hn,held_y=hy,held_old=check['m']>=0,**info,
            **{'edit_'+k:v for k,v in arm.items()},**{'held_edit_'+k:v for k,v in h_arm.items()}))
    files = [Path(__file__),*(Path(__file__).with_name('ci26_'+k+'.py') for k in
                      ('bpr','net_gate','reopen','transport','selection_trial'))]
    atomic(dest,dict(n=t,hold=h,fit=n,fit_names=names,smoke=smoke,base=sha,reader=record,
         source=meta['source'],anchor=file_sha256(top),scores=scores,check=verify,
         inputs={p.name:file_sha256(p) for p in files},data=file_sha256(dest_np),
         continued=int(info['go'].sum()),held_continued=int(h_info['go'].sum()),
         peak_mib=torch.cuda.max_memory_reserved()//2**20,
         scope='Conditional boundary probe on frozen pilot. All RGB. Train-side check is not unseen by the primary. '
               'Matched holds first-read population, not its old instruction. Other arms use one or two paid reads. '
               'Interventions computed offline; not a throughput claim. Internal test development only.'))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('root','pilot','dest'):
        p.add_argument(k,type=Path)
    p.add_argument('--smoke',action='store_true')
    run(**vars(p.parse_args()))
