"""Read-only train-split diagnostics for joint readers, before and after calibration."""
import argparse
import hashlib
import io
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from fate_oia.engine.ci26_base import (atomic, file_sha256, loader, make_base, object_sha256,
                                      restore_task, seed_all, truth)
from fate_oia.engine.ci26_bench import setup
from fate_oia.engine.ci26_deploy import device_copy, views
from fate_oia.engine.ci26_locus import locations
from fate_oia.models.ci26_policy import choose, margin, start, take


def guided(policy,s,st,t):
    ix = (4*torch.arange(25,device=st['z'].device)).expand(len(st['p']),-1)
    return choose(policy.menu(s,st,t),ix)


def moved(policy,s,st,ins):
    sites = locations(policy.reader,ins)[:,1,:,:,0]
    cells = sites//80//5*16+sites%80//5
    other = policy.rebind(s,st,0,dict(ins,centers=cells,sites=sites))
    for field in ('permission','partner','op','question'):
        if not torch.equal(ins[field],other[field]):
            raise ValueError('Mismatched control: '+field)
    if not torch.equal(sites,other['sites']) or not other['legal'].all():
        raise ValueError('Incorrect alternative footprint')
    return other


def observe(policy,s,st,t,ins,values=None):
    return policy.observe(s,st,t,ins,ins['legal'],values=values)


def second(policy,s,st,live,obs,sham):
    # Choose one fixed first question without gold or proposals. Never write to z or p.
    pick = margin(s,st).abs().argmin(-1)
    pre = choose(live,pick)
    fixed = dict(z=st['z'][:,None],p=st['p'][:,None])
    def prefix(read):
        return policy.advance(st,pre,choose(read,pick),fixed)
    good,bad = prefix(obs),prefix(sham)
    for key in ('p','z','used','op','spent'):
        if not torch.equal(good[key],bad[key]):
            raise AssertionError('History intervention changed '+key)
    actual,other = guided(policy,s,good,1),guided(policy,s,bad,1)
    # Decompose the total history effect into route and interpretation on the same sites.
    locked = policy.rebind(s,bad,1,actual)
    for key in ('sites','permission','centers','op','legal'):
        if not torch.equal(actual[key],locked[key]):
            raise ValueError('Second-step replay drift: '+key)
    a = observe(policy,s,good,1,actual)
    b = observe(policy,s,bad,1,locked,a['values'])
    c = observe(policy,s,bad,1,other)
    return dict(first_id=pick,second_ok=actual['legal'] & other['legal'],
                changed=(actual['sites']!=other['sites']).any(-1),
                changed_partner=actual['partner']!=other['partner'],
                second=a['proposal'],locked=b['proposal'],rerouted=c['proposal'])


def questions(policy,s):
    st = start(s)
    live = guided(policy,s,st,0)
    alt = moved(policy,s,st,live)
    if not live['legal'].all() or not (live['op']==0).all():
        raise AssertionError('Expected a legal guided layer operator')
    lower = live['score'][...,0] < alt['score'][...,0]-1.e-5
    if lower.any():
        raise AssertionError('A ranked guided positive lost to its displaced control')
    a = observe(policy,s,st,0,live)
    b = observe(policy,s,st,0,alt)
    sham = observe(policy,s,st,0,live,b['values'])
    rev = observe(policy,s,st,0,alt,a['values'])
    zero = observe(policy,s,st,0,live,torch.zeros_like(a['values']))
    if zero['proposal'].count_nonzero():
        raise AssertionError('Nonzero proposal without measured content')
    no_prior = guided(policy,dict(s,prior=torch.zeros_like(s['prior'])),st,0)
    no_obs = observe(policy,dict(s,prior=torch.zeros_like(s['prior'])),st,0,no_prior)
    rows = second(policy,s,st,live,a,sham)
    rows.update(z=st['z'],prior=st['p']>=s['tau'],cut=s['tau'].expand_as(st['z']),
                centers=live['centers'],partner=live['partner'],true=a['proposal'],
                other=b['proposal'],sham=sham['proposal'],reverse=rev['proposal'],
                no_pred=no_obs['proposal'],pred_changed=(live['sites']!=no_prior['sites']).any(-1))
    return rows


def scores(r,y):
    z,base,cut = r['z'],r['prior'],r['cut']
    def effects(shift,target=None):
        delta = (shift.diagonal(dim1=1,dim2=2) if target is None else
                 shift.gather(-1,target[...,None]).squeeze(-1))
        v,gold,tau,old = [(x if target is None else take(x,target)) for x in (z,y,cut,base)]
        err = F.binary_cross_entropy_with_logits(v+delta,gold,reduction='none')
        change = ((v+delta).sigmoid()>=tau)!=old
        ok = old==gold.bool()
        return err,change & ~ok,change & ok
    loss = {k:effects(r[k])[0] for k in ('true','other','sham','reverse','second','locked','rerouted','no_pred')}
    initial = F.binary_cross_entropy_with_logits(z,y,reduction='none')
    wrong = base!=y.bool()
    _,fix,harm = effects(r['true'])
    _,reverse_fix,reverse_harm = effects(-r['true'])
    partner = r['partner']
    if (partner<0).any() or ((partner<4)==(torch.arange(25,device=z.device)<4)).any():
        raise AssertionError('Expected cross-task partners')
    pair = effects(r['true'],partner)[0]
    live = loss['true']
    supports = ((live<initial)&(live<loss['sham'])&(pair<take(initial,partner))&
                (pair<effects(r['sham'],partner)[0]))
    direct = loss['locked']-loss['second']
    route = loss['rerouted']-loss['locked']
    total = loss['rerouted']-loss['second']
    if not torch.allclose(direct+route,total,atol=1.e-6,rtol=1.e-5):
        raise AssertionError('History attribution does not reconcile')
    return dict(initial_wrong=wrong,initial_positive=base,gold=y.bool(),
                gain=initial-live,locked_gain=loss['sham']-live,
                content=.5*(loss['sham']-live+loss['other']-loss['reverse']),
                context=.5*(loss['reverse']-live+loss['other']-loss['sham']),
                fixes=fix,harms=harm,reverse_fixes=reverse_fix,reverse_harms=reverse_harm,
                simultaneous_support=supports,predicate_relocation=r['pred_changed'],
                predicate_gain=loss['no_pred']-live,valid_second=r['second_ok'],
                history_relocation=r['changed'],history_partner=r['changed_partner'],
                history_direct=direct,history_route=route,history_total=total,second_gain=initial-loss['second'])


def summarize(rows):
    stats = {}
    for task,sl in [('act',slice(4)),('exp',slice(4,25))]:
        x = {k:torch.cat([r[k] for r in rows])[:,sl] for k in rows[0]}
        if not all(torch.isfinite(v).all() for v in x.values()):
            raise FloatingPointError('Non-finite diagnostic')
        for group,m in [('all',torch.ones_like(x['gold'])),('wrong',x['initial_wrong']),
                        ('miss',x['gold']&x['initial_wrong']),('false_alarm',~x['gold']&x['initial_wrong'])]:
            d = dict(n=int(m.sum()),second_n=int((m&x['valid_second']).sum()))
            for k,v in x.items():
                mask = m & x['valid_second'] if k.startswith(('history_','second_')) else m
                d[k] = (int(v[mask].sum()) if v.dtype==torch.bool else
                        float(v[mask].double().mean()) if mask.any() else None)
            stats[task+'_'+group] = d
    return stats


@torch.no_grad()
def run(root,dest,count,batch,final):
    if dest.exists() or root.resolve() in dest.resolve().parents or not 0<count<=16082:
        raise ValueError('Choose a new diagnosis outside the source run')
    manifest = json.loads((root/'manifest.json').read_bytes())
    opt = manifest['config']
    if not opt['repair']['aligned'] or not opt['joint_evidence'] or manifest['task_init']!='random':
        raise ValueError('Expected jointly trained random task heads')
    seed = manifest['seed']
    seed_all(seed)
    cfg,ds,_,splits,split = setup(opt)
    if object_sha256(split)!=manifest['split_sha']:
        raise ValueError('Split drift')
    # Take one immutable in-memory snapshot even as the trainer promotes another best.
    raw = (root/'best_base.pth').read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    ck = torch.load(io.BytesIO(raw),map_location='cpu',weights_only=False)
    if ck['identity']!=manifest['identity']:
        raise ValueError('Wrong primary')
    net = make_base(cfg,opt)
    restore_task(net,ck['model'])
    net.eval().requires_grad_(False)
    dep = device_copy(ck['dep'])
    policies = {'joint':net.foundation.trunk.acquisition}
    head_sha = None
    if final:
        from fate_oia.models.ci26_repair import build_policy
        payload = (root/'best_complete.pth').read_bytes()
        head_sha = hashlib.sha256(payload).hexdigest()
        best = torch.load(io.BytesIO(payload),map_location='cpu',weights_only=False)
        if best['identity']!=manifest['identity'] or best['base_sha']!=sha or best['decoder']!=dep['hash']:
            raise ValueError('Incompatible policy')
        trained = build_policy(net.foundation.predicate_head.names,cfg,opt).cuda()
        trained.load_state_dict(best['policy'],strict=True)
        policies['after'] = trained.eval().requires_grad_(False)
    ids = random.Random(seed).sample(splits['B'],count)
    names,rows = [],{}
    for cpu in loader(ds,ids,cfg,batch,0,seed):
        s = views(net,dict(image=cpu['image'].cuda()),dep,True)
        names.extend(cpu['file_name'])
        raw_tau = s['original'].new_tensor([.5]*4+cfg['stage_c']['reason_threshold_prior'])
        uncalibrated = dict(s,p0=s['original'].sigmoid(),tau=raw_tau)
        cases = [('joint_raw',policies['joint'],uncalibrated)] + [(k,p,s) for k,p in policies.items()]
        for key,policy,scene in cases:
            q = questions(policy,scene)
            values = scores(q,truth(cpu).cuda())
            rows.setdefault(key,[]).append({k:v.cpu() for k,v in values.items()})
        del s,uncalibrated,cases,scene
        if len(names)%96==0 or len(names)==count:
            print('PROBED',len(names),count,torch.cuda.max_memory_reserved()//2**20,flush=True)
    if names!=[ds.samples[i].file_name for i in ids] or len(set(names))!=count:
        raise ValueError('Names or order changed')
    stats = {key:summarize(items) for key,items in rows.items()}
    atomic(dest,dict(identity=manifest['identity'],base=sha,head=head_sha,tag=ck['score']['tag'],
                     file_sha=file_sha256(Path(__file__)),smoke=manifest['smoke'],names=names,stats=stats,
                     scope='Train only. Guided cross-layer proposals for 25 questions, before authorization. '
                     'Nearest-margin first prefix; fixed logits. History control is a row/sector-matched '
                     'first purchase, not a no-feedback policy. No claim of endpoint F1 or generalization.'))
    for k,v in stats.items():
        print(k,[(t,v[t]['fixes'],v[t]['harms'],v[t]['gain'],v[t]['history_total'])
                 for t in ('act_all','exp_all','act_wrong','exp_wrong')],flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--count',type=int,default=192)
    p.add_argument('--batch',type=int,default=3)
    p.add_argument('--final',action='store_true')
    run(**vars(p.parse_args()))
