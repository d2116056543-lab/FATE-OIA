"""Training-only predicate content supervision. Keep the deployed Witness identical."""
import copy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import ci33_witness as old
from ci29_parent import check


ARMS=('original','visual','wide','sham','source','svcc')
# Relabelling a whole sibling set changes no term in the contrast. Mix the sets instead.
SHAM=[1,1,2, 0,0,2,2,3,3, 1,1,3, 1,1,0, 2,3,3, 3,2,2]
PLAN=dict(parent=old.PLAN,arms=ARMS,primary='svcc',seed=336701,scale=8.,visual=.20,sibling=.15,
          sham=SHAM,
          margin=1.,cap=3.,address=48,start=390,task_init='fresh',beta_context=1,
          target='same owner and polarity with reports only; wide also uses action-incongruent negatives on annotated frames',
          donor='action, support count and restriction count; maximize label changes then repair prefix collisions',
          admission='both macros improve, reason >=.508, quota >=10/8 with min action -3 and p<.05 for actions; '
                    'vs source quota >=6/6 and both p<.05, visual AP +.020; vs sham and visual +5 action quota; '
                    'both side strata nonnegative and conditional AP nondecreasing; common net>=15; abs rate<=.0015; '
                    'rare AP +.015; no more restriction FP or front subgroup errors')


def rotation(code,group,rng):
    n=len(code)
    if np.unique(group,return_counts=True)[1].max()*2>n:
        return np.arange(n),False
    # For sorted pattern runs the largest run is a maximum-disagreement shift ignoring prefix.
    order=rng.permutation(n)
    order=order[np.argsort(code[order],kind='stable')]
    largest=np.unique(code,return_counts=True)[1].max()
    index=np.empty(n,dtype=int)
    index[order]=np.roll(order,int(largest) if largest<n else 1)
    for i in np.flatnonzero(group[index]==group):
        if group[index[i]]!=group[i]:continue
        valid=np.flatnonzero((group[index]!=group[i])&(group!=group[index[i]]))
        if not len(valid):
            # Always feasible under the majority test; use a prefix-safe rotation as fallback.
            order=order[np.argsort(group[order],kind='stable')]
            index[order]=np.roll(order,int(np.unique(group,return_counts=True)[1].max()))
            break
        value=(code[index[valid]]!=code[i]).astype(int)+(code[index[i]]!=code[valid]).astype(int)
        value-=(code[index[valid]]!=code[valid]).astype(int)
        j=valid[value.argmax()]
        index[i],index[j]=index[j],index[i]
    check(np.array_equal(np.sort(index),np.arange(n)) and (group[index]!=group).all(),'Prefix repair')
    return index,True


def donors(y,group):
    rng=np.random.default_rng(PLAN['seed'])
    z=y.copy()
    records=[]
    for j in range(4):
        cols=4+np.flatnonzero(np.asarray(old.OWNER)==j)
        a=y[:,cols[cols<19]].sum(1)
        b=y[:,cols[cols>=19]].sum(1)
        key=100*y[:,j]+10*a+b
        val=y[:,cols]@(1<<np.arange(len(cols)))
        rows=np.arange(len(y))
        active=a+b>0
        bound=0
        for k in np.unique(key[active]):
            ix=np.flatnonzero(key==k)
            pick,ok=rotation(val[ix],group[ix],rng)
            if ok:rows[ix]=ix[pick]
            bound+=int(min(len(ix),2*(len(ix)-np.unique(val[ix],return_counts=True)[1].max())))
        moved=rows!=np.arange(len(y))
        z[:,cols]=y[rows][:,cols]
        changed=val[rows]!=val
        check((group[rows[moved]]!=group[moved]).all() and np.array_equal(np.sort(rows),np.arange(len(y))) and
              (key[rows]==key).all() and int(changed.sum())<=bound,'Assignment')
        records.append(dict(eligible=int(active.sum()),swapped=int(moved.sum()),changed=int(changed.sum()),
                            unconstrained_max=bound,unmoved=int((active&~moved).sum())))
    np.testing.assert_array_equal(y.sum(0),z.sum(0))
    return z,records


def build(ref):
    nets=nn.ModuleDict({k:copy.deepcopy(ref) for k in ARMS})
    init=torch.randn((21,128),generator=torch.Generator().manual_seed(PLAN['seed']))*.025
    for k in ARMS[1:]:
        m=nets[k]['detail']
        m.content=nn.Parameter(init.to(m.aq).clone())
        m.intercept=nn.Parameter(ref['field'].prior[4:].detach().logit().clone())
    return nets


def pure(h,raw):
    m=h['detail']
    key,value=m.kv(raw.flatten(1,2)).chunk(2,-1)
    key=F.layer_norm(key+m.pos(h['field'].geo),(128,))
    value=F.layer_norm(value,(128,))
    q=F.layer_norm(m.rq.bias.reshape(21,128),(128,)).expand(len(raw),-1,-1)
    hr,addr=old.read(q,key,value,PLAN['address'])
    signal=PLAN['scale']*F.cosine_similarity(F.layer_norm(hr,(128,)),m.content,dim=-1)
    return signal+m.intercept,signal,addr


def loss_parts(raw_score,signal,y,owner,prior,wide=False):
    target=y[:,4:]
    m=F.one_hot(owner,4).to(y)
    group=target@m>0
    support=torch.arange(21,device=y.device)<15
    # Negative labels only describe non-reporting. No claim of true spatial absence.
    same=(owner[:,None]==owner)&(support[:,None]==support)
    mask=(target.bool()[:,:,None]&same).any(1)
    if wide:
        mask=mask | group[:,owner] | ((y[:,:4][:,owner].bool()!=support)&target.any(1,keepdim=True))
    pw=((1-prior[4:])/prior[4:]).sqrt().clamp(1.,8.)
    weight=mask.to(y)*(1.+target*(pw-1.))
    bce=F.binary_cross_entropy_with_logits(raw_score,target,reduction='none')
    visual=((weight*bce).sum(0)/weight.sum(0).clamp_min(1.)).mean()
    # Compare only labels in the same direction AND polarity, not an easy support-vs-restriction pair.
    # A separate trainable intercept cannot pay the margin.
    pair=target.bool()[:,:,None]&~target.bool()[:,None,:]&same
    penalty=F.softplus(PLAN['margin']-signal[:,:,None]+signal[:,None,:])
    bounded=penalty/(1.+penalty/PLAN['cap'])
    n=pair.to(y).sum(-1)@m
    per=((bounded*pair).sum(-1)@m)/n.clamp_min(1.)
    sibling=per.sum()/(n>0).sum().clamp_min(1)
    return visual,sibling,mask,pair


def objective(p,h,raw,y,g,k,active,probe):
    main,info,counts=old.objective(p,h,raw,y,g,'paired',active,active and probe and k=='original')
    if not active or k=='original':
        if probe and not active:info=dict(loss=float(main.detach()),active=False)
        return main,info,counts
    m=h['detail']
    logits,signal,addr=pure(h,raw)
    target=p.source_y if k=='source' else y
    owner=torch.tensor(SHAM if k=='sham' else old.OWNER,device=y.device)
    vis,sib,mask,pairs=loss_parts(logits,signal,target,owner,h['field'].prior,wide=k=='wide')
    added=PLAN['visual']*vis+(0. if k=='visual' else PLAN['sibling'])*sib
    if probe:
        exclude=(m.rq.weight,m.rout,m.aq,h['field'].factor,*m.cond.parameters())
        forbidden=torch.autograd.grad(added,exclude,allow_unused=True,retain_graph=True)
        check(all(z is None for z in forbidden),'Shortcut in visual branch')
        params=(m.kv.weight,m.pos.weight,m.rq.bias)
        own=torch.autograd.grad(added,params,retain_graph=True)
        base=torch.autograd.grad(main,params,retain_graph=True)
        info=dict(visual=float(vis.detach()),sibling=float(sib.detach()),active=int(mask.sum()),pairs=int(pairs.sum()),
                  per_reason=pairs.sum((0,2)).tolist(),shortcut=False,budget=bool((addr.gt(0).sum(-1)==48).all()))
        for tag,u,v in zip(('kv','pos','bias'),own,base):
            info[tag]=float(u.norm())
            info[tag+'_relative']=float(u.norm()/v.norm().clamp_min(1.e-12))
            info[tag+'_cos']=float(F.cosine_similarity(u.flatten(),v.flatten(),dim=0))
    return main+added,info,counts
