"""Matched RGB training. Each head runs independently and uses the same fixed signed-mass decoder."""
import argparse
import copy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ci29_parent import check, prepare, SEED, sha, read
import ci33_bpe as patch
import ci33_mjs_trial as run4
import ci33_risk as study
from ci33_moments import grammar


RECEIPT='f2f6b64b494fc6ff24dd8769080b0c11ea5081856f09be18bc2b8ba5fde6798e'
WRITE='8ef89f3220f42c5da71026c796fd524f85756d026ae62d3841edb4786c9e8b43'


def replay(v,delta,spec):
    z=run4.axis.read(v[:,0],v[:,1],spec)
    def side(u):
        return run4.dec.signed_readout(u[:,0],u[:,1],spec['edges'],spec['prior'],mode='mirror_only')[:,13:]
    before=side(v);m=np.abs(np.asarray(spec['edges'])[:,9:]).sum(0)
    t=v.astype(float);t[:,0,13:]+=delta;t[:,1,13:]+=delta[:,run4.dec.PI[13:]-13]
    a=np.logaddexp(0.,before);b=np.logaddexp(0.,side(t))
    def mass(x):return (x*m).reshape(-1,4,3).sum(-1)
    u=b*np.repeat(mass(a)/mass(b),3,axis=1)
    np.testing.assert_allclose(mass(a),mass(u),rtol=0,atol=2.e-12)
    z[:,13:]+=u+np.log(-np.expm1(-u))-before
    return z


@torch.no_grad()
def observe(p,h,raw,pars,controls):
    s=run4.diag.extract(p.mod,h,raw,False);m=h['detail']
    loc,aux,_,_=run4.diag.read(p.mod,h,s,s['live'])
    check((aux['aa'].gt(0).sum(-1)==96).all() and (s['ar'].gt(0).sum(-1)==48).all(),'Read budget')
    v=F.layer_norm(m.kv(raw.flatten(1,2)).chunk(2,-1)[1],(128,))
    w,i=s['ar'][:,9:].topk(48,-1);x=v[torch.arange(len(v),device=v.device)[:,None,None],i]
    u,f=patch.patch_stats((x*m.rout[9:,None]).sum(-1),w).chunk(2)
    moments=(.75*u+.25*f[:,(run4.dec.PI[13:]-13).tolist()])[:,:,[1,2]]
    delta=((moments-pars[0])*pars[1]).sum(2).clamp(-1.5,1.5)
    def pair(t):return torch.stack(t.chunk(2),1).cpu().numpy()
    out=dict(views=pair(loc['z']),delta=delta.cpu().numpy())
    if controls:
        cos,_,att=study.angular(m,s);check(torch.equal(att,aux['aa']),'Angular address drift')
        out['cos']=pair(cos)
        alt,ctl,_,_=run4.diag.read(p.mod,h,s,s['static'])
        out.update(static=pair(alt['z'][:,:4]),field=pair(s['field']['z'][:,:4]),
                   changed=pair((aux['aa'].gt(0)&ctl['aa'].eq(0)).sum(-1).byte()),moments=moments.cpu().numpy())
        mis=study.old.predict(p.mod,h,raw,'paired','misroute')[1]['z']
        check(torch.equal(mis[:,4:],loc['z'][:,4:]),'Wrong-owner intervention changed predicate labels')
        out['wrong']=pair(mis[:,:4])
    return out


@torch.no_grad()
def evaluate(p,nets,root,m,pars):
    from fate_oia.engine.ci26_base import OrderedImages,log,truth
    from fate_oia.engine.ci27_replay import atomic_npz
    from fate_oia.engine.train_ci26 import check_batch_names
    nets.eval();out={};scores={}
    for k,h in nets.items():
        f=h['field'];out[k+'_edges']=(f.signs*F.softplus(f.factor)).cpu().numpy()
    loader=OrderedImages(p.ds,p.cfg,30,3,SEED+1)
    ref=root.parent/'ci29_ci33steer01/pred.npz'
    check(sha(ref)=='417f74bb84c7f725834b2d71da9383725e38b2a7a18d8a8c21e48881ccdf3e34','Comparator')
    for part,ids in [('outer',p.outer),('cal',p.cal)]:
        names=[p.ds.samples[i].file_name for i in ids];labels=np.asarray([p.ds.samples[i].action+p.ds.samples[i].reason for i in ids],bool)
        pos=0;rows={};scores[part]={};prefix=part+'_'
        for b in loader.order(ids):
            n=check_batch_names([b],names,pos);np.testing.assert_array_equal(truth(b).numpy(),labels[pos:pos+n])
            raw=run4.encode(p,b['image'].cuda(non_blocking=True))
            for k,h in nets.items():
                if not pos:run4.exact_path(p,h,raw)
                for key,value in observe(p,h,raw,pars,k in study.PLAN['controls']).items():
                    rows.setdefault(prefix+k+'_'+key,[]).append(value)
            pos+=n
            if pos==n or pos%900==0 or pos==len(ids):log(root,part,n=pos)
        check(pos==len(ids),'Incomplete evaluation');out.update({j:np.concatenate(t) for j,t in rows.items()})
        out[prefix+'names']=np.asarray(names);out[prefix+'y']=labels
        with np.load(ref,allow_pickle=False) as a:
            for key in ['names','y','views','delta']:
                field=prefix+('original_' if key in ('views','delta') else '')+key
                np.testing.assert_array_equal(out[field],a[prefix+key])
        for k in nets:
            spec=dict(prior=m['prior'],groups=m['groups'],mirror=.25,reflect=run4.dec.PI.tolist(),tau=m['tau'],
                      edges=out[k+'_edges'].tolist())
            z=replay(out[prefix+k+'_views'],out[prefix+k+'_delta'],spec)
            prob=run4.dec.sigmoid(z);bits=prob>=p.tau
            scores[part][k]=run4.audit.evaluate(labels,bits,prob,bits)['f1']
        log(root,'measured',part=part,scores=scores[part])
    return scores,atomic_npz(root/'pred.npz',**out)


def run(root,resume,smoke):
    from fate_oia.engine.ci26_base import atomic,log,object_sha256,digest_state,OrderedImages
    from fate_oia.engine.train_ci26 import verify_space,shuffled
    p=prepare('pilot');ref=study.old.fresh(p)['paired'];nets=nn.ModuleDict({k:copy.deepcopy(ref) for k in study.ARMS})
    parts=[p.fit,p.cal,p.outer];groups=np.asarray(p.groups)
    check([len(i) for i in parts]==[11646,1312,3124] and not any(set(groups[x])&set(groups[y])
          for i,x in enumerate(parts) for y in parts[:i]),'Split')
    src=root.parent/'ci29_ci33bpe01/COMPLETE.json';check(sha(src)==RECEIPT,'Frozen decoder')
    par=read(src)['params']['bipolar'];pars=[torch.as_tensor(np.asarray(par[k])[13:,1::2],device='cuda') for k in ('mean','coef')]
    labels=np.asarray([p.ds.samples[i].action+p.ds.samples[i].reason for i in p.fit],bool)
    stats=study.strata(labels);p.risk=study.tensors(stats,'cuda')
    init={k:digest_state(h.state_dict()) for k,h in nets.items()};check(len(set(init.values()))==1,'Initialization')
    m=dict(plan=study.PLAN,strata=stats,arms=list(nets),seed=SEED,initial=init,public=p.public,calibration=RECEIPT,pars=par,
           source={f.name:sha(f) for f in sorted(Path(__file__).parent.glob('*.py'))},split=[object_sha256(q) for q in parts],
           fit=len(p.fit),outer=len(p.outer),uses_test=False,feature_cache=False,task_init='fresh',tau=p.tau.tolist(),
           prior=ref['field'].prior.tolist(),groups=grammar(labels)[:2],parameters={k:sum(t.numel() for t in h.parameters()) for k,h in nets.items()})
    m['identity']=object_sha256(m);prev=run4.study
    try:
        run4.study=study
        if smoke:
            opt=torch.optim.AdamW(nets.parameters(),lr=.00075,weight_decay=.03)
            ids=shuffled(p.fit,SEED+2)[:30];batch=next(iter(OrderedImages(p.ds,p.cfg,30,1,SEED).order(ids)))
            g=np.unique(groups,return_inverse=True)[1].reshape(-1)[ids]
            for t in (1,390):
                val,d,_,_=run4.step(p,nets,opt,batch,g,t,True)
                check(torch.isfinite(val).all() and (len(set(val.tolist()))==1 if t==1 else set(d)==set(nets)),'Training smoke')
            check(len({digest_state(h.state_dict()) for h in nets.values()})==len(nets),'Identical updates')
            raw=run4.encode(p,batch['image'].cuda());h=nets[study.PLAN['primary']];run4.exact_path(p,h,raw)
            obs=observe(p,h,raw,pars,True);f=h['field'];w=(f.signs*F.softplus(f.factor)).detach().cpu().numpy()
            spec=dict(m,mirror=.25,reflect=run4.dec.PI.tolist(),edges=w)
            check(np.isfinite(replay(obs['views'],obs['delta'],spec)).all(),'Deployment smoke')
            print('TRAIN_OK',m['identity'],d,torch.cuda.max_memory_reserved()//2**20,flush=True);return
        if resume:check(read(root/'manifest.json')==m,'Resume mismatch')
        else:atomic(root/'manifest.json',m)
        log(root,'init',identity=m['identity'],free_mib=verify_space(root,p.opt))
        run4.train(p,nets,root,m['identity'],resume,False)
    finally:run4.study=prev
    trained={k:digest_state(h.state_dict()) for k,h in nets.items()}
    check(trained['original']==run4.PARENT,'Original drift')
    log(root,'reference',write_exact=trained['write']==WRITE,write=trained['write'])
    scores,digest=evaluate(p,nets,root,m,pars)
    check(all(trained[k]==digest_state(h.state_dict()) for k,h in nets.items()) and digest_state(p.backbone.state_dict())==p.public,'Drift')
    atomic(root/'COMPLETE.json',dict(identity=m['identity'],n=3124,cal=1312,steps=run4.TOTAL,exact=True,scores=scores,
           trained=trained,checkpoint=sha(root/'last.pth'),files={'pred.npz':digest,'gradients.json':sha(root/'gradients.json'),
                                                              'alignment.json':sha(root/'alignment.json')}))
    log(root,'complete',scores=scores,digest=digest)


if __name__=='__main__':
    import msvcrt
    from fate_oia.engine.ci26_base import log
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--resume',action='store_true');ap.add_argument('--smoke',action='store_true');args=ap.parse_args()
    if args.smoke:run(**vars(args))
    else:
        args.root.mkdir(exist_ok=args.resume);check(not (args.root/'COMPLETE.json').exists(),'Completed')
        with (args.root/'lock').open('a+b') as lock:
            lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            try:run(**vars(args))
            except Exception as exc:log(args.root,'failed',message=str(exc)[:420]);raise
            finally:lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)
