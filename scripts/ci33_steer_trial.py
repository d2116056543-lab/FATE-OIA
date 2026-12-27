"""Move lateral evidence within each signed triplet *before* the action query, not into its total vote."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import ci33_bpe as patch
import ci33_null_trial as parent
import ci33_null_exact as exact
import ci33_witness as witness
from ci29_parent import prepare,check,read,sha
from ci30_predicate import PI
from ci33_trial import encode
from fate_oia.engine.ci26_base import OrderedImages,atomic,digest_state,log,object_sha256,truth
from fate_oia.engine.ci27_replay import atomic_npz
from fate_oia.engine.train_ci26 import check_batch_names


RECEIPT='f2f6b64b494fc6ff24dd8769080b0c11ea5081856f09be18bc2b8ba5fde6798e'
ARMS=['both','query','score','rotate','negative','strong','strong_negative']
PLAN=dict(primary='both',arms=ARMS,fit=0,cal=1312,outer=3124,batch=30,mirror=.25,cache=False,test=False,
          seed=334097,stress=4,source=RECEIPT,screen='vs mass: both parts action F1 and equal TP improve; '
          'no decline in reason F1; outer >=8 extra action TP, >rotate and negative by >=3 each, prefix p<.05')


def route(p,t,arm):
    # Input gates are confidences; output weights preserve their within-image, within-role L1 masses.
    x=p[:,9:].reshape(-1,4,3).double();u=t.reshape(-1,4,3).double()
    if arm=='rotate':u=u.roll(1,-1)
    if arm in ('negative','strong_negative'):u=-u
    if arm in ('strong','strong_negative'):u=u*PLAN['stress']
    q=x*u.exp();q=q*(x.sum(-1,keepdim=True)/q.sum(-1,keepdim=True).clamp_min(1.e-24))
    check(torch.isfinite(q).all() and (q.sum(-1)-x.sum(-1)).abs().max()<1.e-8,'Mass')
    return torch.cat((p[:,:9],q.flatten(1).to(p)),1)


def steer(p,head,raw,pars):
    field,local,aux,_,_=witness.predict(p.mod,head,raw,'paired');m=head['detail'];f=head['field']
    k,v=m.kv(raw.flatten(1,2)).chunk(2,-1);k=F.layer_norm(k+m.pos(f.geo),(128,));v=F.layer_norm(v,(128,))
    w,ix=aux['ar'][:,9:].topk(48,-1);values=v[torch.arange(len(v),device=v.device)[:,None,None],ix]
    a,b=patch.patch_stats((values*m.rout[9:,None]).sum(-1),w).chunk(2)
    offsets=(PI[13:]-13).tolist();stat=.75*a+.25*b[:,offsets]
    delta=((stat[:,:,[1,2]]-pars[0])*pars[1]).sum(-1).clamp(-1.5,1.5)
    inc=torch.cat((delta,delta[:,offsets]),0);z=local['z'];pr=z[:,4:].sigmoid()
    # Log-ratio of evidence masses, computed per view. A groupwise normalizer cancels in route().
    r=z[:,13:].double();tilt=F.softplus(r+inc).log()-F.softplus(r).log()
    mask=F.one_hot(witness.mapping('paired',v.device),4).float().T;hr=aux['hr']
    role=torch.cat((m.role[0](hr[:,:15]),m.role[1](hr[:,15:])),1)
    def condition(weights):return mask@(role*weights.unsqueeze(-1))
    c=aux['c'];check(torch.equal(c,condition(pr)),'Original conditions')
    def compute(query,score):
        qa=F.layer_norm(m.aq+m.cond(query),(128,));h,aa=witness.read(qa,k,v-v.mean(1,keepdim=True),96)
        u=m.path[0](h)+m.path[1](score)+m.path[2](h*m.path[3](score).tanh())
        da=(F.gelu(F.layer_norm(u,(128,)))*m.aout).sum(-1)
        return p.mod.addon.marginal(field['energy']+da@f.states.T,f.states),aa
    orig,att=compute(c,c);check(torch.equal(orig,z[:,:4]) and torch.equal(att,aux['aa']),'Replay')
    act=[];changed=[];shift=[]
    for arm in ARMS:
        new=condition(route(pr,tilt,arm));query=c if arm=='score' else new;cost=c if arm=='query' else new
        j,addr=compute(query,cost);check(torch.equal(new[:,:2],c[:,:2]) and torch.equal(addr[:,:2],att[:,:2]),'Owner leak')
        check((addr.gt(0).sum(-1)==96).all(),'Budget')
        if arm=='score':check(torch.equal(addr,att),'Changed query')
        act.append(j);changed.append((addr.gt(0)&att.eq(0)).sum(-1).byte());shift.append((new-c).norm(dim=-1))
    def pair(x):return torch.stack(x.chunk(2),1).cpu().numpy()
    return dict(views=pair(z),action=pair(torch.stack(act,1)),changed=pair(torch.stack(changed,1)),
                shift=pair(torch.stack(shift,1)),delta=delta.cpu().numpy())


@torch.no_grad()
def run(root,smoke):
    p=prepare('pilot');h,spec=exact.same_flags(p);src=root.parent/'ci29_ci33bpe01'/'COMPLETE.json'
    check(sha(src)==RECEIPT,'Fit transfer');params=read(src)['params']['bipolar']
    pars=[torch.as_tensor(np.asarray(params[k])[13:,1::2],device='cuda') for k in ('mean','coef')]
    groups=np.asarray(p.groups);parts=[p.fit,p.cal,p.outer];ref=Path('..')/parent.PARENT
    check(sha(ref/'pred.npz')==read(ref/'COMPLETE.json')['files']['pred.npz'] and not any(set(groups[x])&set(groups[y])
          for i,x in enumerate(parts) for y in parts[:i]),'Membership')
    with np.load(ref/'pred.npz',allow_pickle=False) as f:
        np.testing.assert_array_equal(f['names'],p.names);target=np.stack([f['paired_native'],f['paired_flip']],1)
    meta=dict(plan=PLAN,parent=parent.IDENTITY,weight=parent.WEIGHT,public=p.public,spec=spec,
              source={f.name:sha(f) for f in sorted(Path(__file__).parent.glob('*.py'))},
              split=[object_sha256(list(ids)) for ids in parts]);ident=meta['identity']=object_sha256(meta)
    if not smoke:
        root.mkdir(exist_ok=False);atomic(root/'manifest.json',meta);log(root,'init',identity=ident)
        atomic(root/'last.pth',dict(identity=ident,params=params,weight=parent.WEIGHT))
    output={};loader=OrderedImages(p.ds,p.cfg,30,0 if smoke else 3,PLAN['seed'])
    for part,ids in [('outer',p.outer),('cal',p.cal)]:
        if smoke:ids=ids[:30]
        names=[p.ds.samples[i].file_name for i in ids];labels=np.asarray([p.ds.samples[i].action+p.ds.samples[i].reason for i in ids],bool)
        pos=0;rows={}
        for batch in loader.order(ids):
            n=check_batch_names([batch],names,pos);sl=slice(pos,pos+n);np.testing.assert_array_equal(truth(batch).numpy(),labels[sl])
            obs=steer(p,h,encode(p,batch['image'].cuda(non_blocking=True)),pars)
            if part=='outer':np.testing.assert_array_equal(obs['views'],target[sl])
            for k,a in obs.items():rows.setdefault(k,[]).append(a)
            pos+=n
            if not smoke and (pos==30 or pos%1000==0 or pos==len(ids)):
                log(root,part,n=pos,peak_mib=torch.cuda.max_memory_reserved()//2**20)
        check(pos==len(ids) and digest_state(h.state_dict())==parent.WEIGHT and
              digest_state(p.backbone.state_dict())==p.public and all(t.grad is None for t in h.parameters()),'Model drift')
        output.update({part+'_'+k:np.concatenate(a) for k,a in rows.items()})
        output[part+'_names']=np.asarray(names);output[part+'_y']=labels
    if smoke:print('TRAIN_OK',ident,obs['action'].shape,flush=True);return
    result=atomic_npz(root/'pred.npz',**output)
    atomic(root/'COMPLETE.json',dict(identity=ident,n=3124,cal=1312,fit=0,exact=True,scores={},
                                     files={'pred.npz':result},checkpoint=sha(root/'last.pth')))
    log(root,'complete',identity=ident,sha=result)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--smoke',action='store_true')
    a=ap.parse_args();check(not a.root.exists(),'Unexpected destination')
    try:run(**vars(a))
    except Exception as exc:
        if a.root.is_dir():log(a.root,'failed',message=str(exc)[:350])
        raise
