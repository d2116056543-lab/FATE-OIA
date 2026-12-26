"""Read-only RGB replay: can the learned mode scores discriminate causes given the action?"""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np


def auc(y,score):
    y=np.asarray(y,dtype=bool)
    score=np.asarray(score,dtype=float)
    if y.shape!=score.shape or y.ndim!=1 or not np.isfinite(score).all(): raise ValueError('Invalid rank inputs')
    if not y.any() or y.all(): return None
    idx=np.argsort(score,kind='stable'); last=np.r_[np.diff(score[idx])!=0,True]
    t=y[idx].cumsum()[last]; f=(~y[idx]).cumsum()[last]
    return float(np.diff(np.r_[0,t])@(f-.5*np.diff(np.r_[0,f]))/(t[-1]*f[-1]))


def audit_modes(y,quality):
    result={}
    for j,name in enumerate(('open_vs_follow','control_vs_obstacle','left_explicit_vs_other','right_explicit_vs_other')):
        positive=y[:,j].astype(bool)
        first=y[:,(slice(5,7),slice(11,13),slice(13,16),slice(16,19))[j]].any(1)
        if j<2:
            second=y[:,4].astype(bool) if j==0 else y[:,7:11].any(1)
            selected=positive&(first!=second)
        else:
            selected=positive
        out=dict(first=int((selected&first).sum()),second=int((selected&~first).sum()),arms={})
        for k,q in quality.items():
            diff=q[selected,j,0]-q[selected,j,1]
            out['arms'][k]=dict(auc=auc(first[selected],diff),
                first_weight=float((1./(1.+np.exp(-np.clip(diff,-60,60)))).mean()),
                sd=float(diff.std()))
        result[name]=out
    return result


def capacity(y,base,real,lo,hi):
    # With frozen experts, mixing is monotone between their endpoints. The
    # truth-aware selector is a ceiling only, never a prediction strategy.
    if not all(x.shape==y.shape and x.dtype==bool for x in (base,real,lo,hi,y)):
        raise ValueError('Invalid action decisions')
    if (lo&~real).any() or (real&~hi).any(): raise ValueError('Mixture outside endpoints')
    routable=lo!=hi
    oracle=np.where(routable,y,lo)
    with_skip=np.where(base==y,base,oracle)
    def metrics(v):
        f=2*(v&y).sum(0)/np.maximum(1,v.sum(0)+y.sum(0))
        return dict(macro=float(f.mean()),per_action=f.tolist())
    events=dict(errors=base!=y,sensitive=routable,reachable=(base!=y)&(oracle==y),
                routing_missed=(base!=y)&routable&(real!=y),unreachable=(base!=y)&(oracle!=y),
                forced_harm=(base==y)&(oracle!=y),avoidable_harm=(base==y)&routable&(real!=y),
                fixed=(real==y)&(base!=y),harmed=(real!=y)&(base==y))
    return dict(truth_aware=True,real=metrics(real),base=metrics(base),routing_only=metrics(oracle),
                routing_or_skip=metrics(with_skip),counts={k:v.sum(0).tolist() for k,v in events.items()})


def endpoints(h,roles,raw,z):
    import torch
    splitter=roles.split_update
    observed=[]
    def observe(parent,q,change):
        hard=torch.full_like(q,-torch.inf); hard[...,0]=0.
        a,b=splitter(parent,hard,change),splitter(parent,hard.flip(-1),change)
        observed.append((torch.minimum(a,b),torch.maximum(a,b)))
        return splitter(parent,q,change)
    with patch.object(roles,'split_update',observe):
        delta,q=h(raw,z,'real')
    (low,high),=observed
    return q.cpu().numpy(),np.stack([x.cpu().numpy() for x in (delta[:,:4],low,high)])


def run(root,snapshot):
    sys.path.insert(0,str(snapshot.resolve()))
    import torch
    import ci32_trial as trial
    import ci32_roles as roles
    import ci29_parent as parent
    from ci30_predicate import PI,sigmoid
    from ci29_parent import check,read,sha
    from fate_oia.engine.ci26_base import OrderedImages,atomic,console,truth,digest_state
    from fate_oia.engine.train_ci26 import check_batch_names

    original=read(root/'manifest.json'); end=read(root/'COMPLETE.json')
    check(not (root/'role_quality.json').exists() and original['reader']=='ci32_roles','Unexpected run')
    check(sha(root/'reader.pth')==end['files']['reader.pth'] and end['exact'],'Reader digest')
    p,_,nets,meta=trial.setup(original['mode'],None,roles)
    check(meta==original and meta['identity']==end['identity'],'Snapshot changed')
    ck=torch.load(root/'reader.pth',map_location='cpu',weights_only=True)
    check(ck['step']==end['steps'] and ck['identity']==meta['identity'],'Checkpoint mismatch')
    nets.load_state_dict(ck['arms'],strict=True); nets.eval().requires_grad_(False)
    data=OrderedImages(p.eval_ds,p.cfg,30,3,parent.SEED+1)
    check(sha(root/'pred.npz')==end['files']['pred.npz'],'Prediction digest')
    with np.load(root/'pred.npz',allow_pickle=False) as f:
        check(p.names==f['names'].tolist() and np.array_equal(p.y,f['y']) and np.array_equal(p.tau,f['tau']),'Rows')
        base=f['baseline'][:,:4]; actual=f['real'][:,:4]
    rows={k:[] for k in roles.TRAIN}; pos=0; scores=[]
    with torch.no_grad():
        for batch in data.order(p.outer):
            size=check_batch_names([batch],p.names,pos); sl=slice(pos,pos+size)
            rgb=batch['image'].cuda(non_blocking=True)
            raw,_,z=parent.encode(p,rgb)
            check(np.array_equal(z.cpu().numpy(),p.native[sl]),'Native replay mismatch')
            q,original_delta=endpoints(nets['real'],roles,raw,z)
            rows['real'].append(q)
            for key,h in nets.items():
                if key!='real': rows[key].append(h(raw,z,key)[1].cpu().numpy())
            del raw
            raw,_,z=parent.encode(p,rgb.flip(-1))
            _,mirror_delta=endpoints(nets['real'],roles,raw,z)
            fused=base[sl]+(.75*original_delta+.25*mirror_delta[:,:,PI[:4]])
            check(np.array_equal(fused[0],actual[sl]),'Two-view output mismatch')
            scores.append(fused)
            del raw
            check(np.array_equal(truth(batch).numpy(),p.y[sl]),'Incorrect order')
            pos+=size
            if pos%900==0 or pos==len(p.outer): console('role audit',pos)
    check(pos==end['n']==len(p.y) and digest_state(nets.state_dict())==digest_state(ck['arms']) and
          digest_state(p.net.state_dict())==meta['frozen'] and digest_state(p.backbone.state_dict())==meta['public'],
          'Incomplete or mutable replay')
    result=audit_modes(p.y.astype(bool),{k:np.concatenate(v) for k,v in rows.items()})
    bits=sigmoid(np.concatenate(scores,axis=1))>=p.tau[:4]
    cap=capacity(p.y[:,:4].astype(bool),sigmoid(base)>=p.tau[:4],*bits)
    atomic(root/'role_quality.json',dict(run=meta['identity'],script=sha(Path(__file__)),n=pos,view='original',
           two_view_action_envelope=cap,replay_exact=True,
           training=False,truth_after_forward=True,conditional_on_observed_action=True,results=result))
    console('routing oracle only',cap)
    for k,r in result.items(): console(k,r['first'],r['second'],{a:v['auc'] for a,v in r['arms'].items()})
    console('CHECKED',sha(root/'role_quality.json'))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for k in ('root','snapshot'): ap.add_argument('--'+k,type=Path,required=True)
    run(**vars(ap.parse_args()))
