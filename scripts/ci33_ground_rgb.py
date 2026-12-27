"""One-shot RGB read of internal grounding statistics, including independent leave-one-out queries."""
import argparse
import math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from ci33_arbitrate_rgb import setup, probe, model, image, WEIGHT, PARENT, digest_state, log, atomic
from ci33_mid_did import digest, read, audit, dec, check, count
from ci33_witness import mapping
from fate_oia.engine.ci27_replay import atomic_npz


PLAN=dict(n=3124,cal=1312,primary='full',trigger=.30,folds=5,seed=13051,threshold=.015,
          alpha=.05,penalty=32.,source='paired-pilot',mode='frozen',cache=False,uses_development=False,
          outputs=['cov','similarity','conflict','variance','concentration','wrong_cov','wrong_similarity',
                   'loo_cov','loo_similarity','direct','query','signed','reason_cov','loo_reason_cov','center_cos'])


@torch.no_grad()
def collect(p,im):
    raw=image.encode(p,im);field,local,aux,_,_=model.predict(p.mod,p.net,raw,'live')
    d=p.net['detail'];f=p.net['field'];owner=mapping('paired',im.device);alt=owner^1
    c,h,hr,aa,ar=(aux[k] for k in ('c','h','hr','aa','ar'))
    key,v=d.kv(raw.flatten(1,2)).chunk(2,-1);dim=v.shape[-1];key=F.layer_norm(key+d.pos(f.geo),(dim,))
    v=F.layer_norm(v,(dim,));avg=v.mean(1,keepdim=True);v=v-avg
    a=field['z'][:,:4];r=local['z'][:,4:];prob=r.sigmoid();role=torch.cat((d.role[0](hr[:,:15]),d.role[1](hr[:,15:])),1)
    effect=role*prob.unsqueeze(-1);c0=c[:,owner]-effect
    check((aa.ne(0).sum(2)==96).all() and (ar.ne(0).sum(2)==48).all(),'Read budget')
    torch.testing.assert_close(aa@v,h,atol=1.e-5,rtol=1.e-5)
    def readout(x,hh):
        u=d.path[0](hh)+d.path[1](x)+d.path[2](hh*d.path[3](x).tanh())
        return (F.gelu(F.layer_norm(u,(dim,)))*d.aout[:, :].unsqueeze(0)[:,owner]).sum(-1)
    q=F.layer_norm(d.aq[owner]+d.cond(c0),(dim,));s=q@key.transpose(1,2)/math.sqrt(dim)
    val,idx=s.topk(96,-1);loo=torch.zeros_like(s).scatter_(2,idx,val.softmax(-1));h0=loo@v
    def cov(w):return (w*ar.gt(0)).sum(-1)
    def inv(w):return (ar*w.gt(0)).sum(-1)
    def sim(x):return F.cosine_similarity(x,hr,dim=-1)
    action=h[:,owner];orig=readout(c[:,owner],action);fixed=readout(c0,action);removed=readout(c0,h0)
    # An additive change to only one binary-state energy has unit slope on its own marginal log-odds.
    sign=prob.new_tensor([1]*15+[-1]*6);variance=(aa@v.square().sum(-1,keepdim=True)).squeeze(-1)-h.square().sum(-1)
    conflict=prob*(1.-(sign*a[:,owner]).sigmoid())
    stats=torch.stack([cov(aa[:,owner]),sim(action),conflict,variance.clamp_min(0.).log1p()[:,owner],
                       aa.square().sum(-1)[:,owner],cov(aa[:,alt]),sim(h[:,alt]),cov(loo),sim(h0),
                       orig-fixed,fixed-removed,(orig-removed)*sign,inv(aa[:,owner]),inv(loo),
                       F.cosine_similarity(action,hr-avg,dim=-1)],-1)
    check(stats.isfinite().all(),'Nonfinite diagnostics')
    return {k:torch.stack(v.chunk(2),1).cpu().numpy() for k,v in dict(stats=stats,field=field['z'],views=local['z']).items()}


def run(data,root,smoke):
    torch.set_num_threads(3);torch.set_float32_matmul_precision('high');mid=data/'ci33_mid01';p=setup(data,mid)
    ds,fit,cal,outer,truth,groups=probe.prepare(data);ref=data/PARENT;spec=read(ref/'joint_replay.json')['spec']
    p.net.requires_grad_(True);sources=['ci33_ground_rgb.py','ci33_arbitrate_rgb.py','ci33_witness.py','ci33_query_probe.py']
    m=dict(plan=PLAN,weight=WEIGHT,groups=[digest(groups[ids].tolist()) for ids in (cal,outer)],spec=spec,
           code={k:audit.sha(Path(__file__).with_name(k)) for k in sources},split=read(data/'ci33_local_rgb.json')['split'])
    m['identity']=digest(m);result={}
    if not smoke:atomic(root/'manifest.json',m);log(root,'init',identity=m['identity'])
    for label,ids in [('outer',outer),('cal',cal)]:
        names=[ds.samples[i].file_name for i in ids];rows={};n=0
        if label=='outer':
            with np.load(ref/'pred.npz',allow_pickle=False) as a:
                np.testing.assert_array_equal(a['names'],names);np.testing.assert_array_equal(a['y'],truth[ids]);target=np.stack((a['paired_native'],a['paired_flip']),1)
        for b,ix in probe.batches(ds,ids,5,0):
            out=collect(p,b['image'].cuda());n+=len(ix)
            if smoke:
                print('GROUND_OK',n,out['stats'].shape,float(abs(out['views']-target[:n]).max()),flush=True);return
            for k,v in out.items():rows.setdefault(k,[]).append(v)
            if n%400==0 or n==len(ids) or n==5:log(root,label,n=n,peak=torch.cuda.max_memory_reserved()//2**20)
        values={k:np.concatenate(v) for k,v in rows.items()};v=values['views'];y=truth[ids].astype(bool)
        z=model.axis.read(v[:,0],v[:,1],spec);cut=dec.logit(spec['tau']);comparison={}
        if label=='outer':
            base=model.axis.read(target[:,0],target[:,1],spec)
            comparison=dict(bits=int(((z>=cut)!=(base>=cut)).sum()),max_diff=float(abs(v-target).max()),exact=bool(np.array_equal(v,target)))
        check(n==len(ids) and digest_state(p.net.state_dict())==WEIGHT and all(x.grad is None for x in p.net.parameters()),'Coverage or parent drift')
        h=atomic_npz(root/(label+'.npz'),names=np.asarray(names),y=y,**values)
        result[label]=dict(n=n,sha=h,f1=count(y,z>=cut),**comparison);print(label,result[label],flush=True)
    atomic(root/'COMPLETE.json',dict(identity=m['identity'],results=result));log(root,'complete',identity=m['identity'])


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--data',required=True,type=Path);a.add_argument('--root',required=True,type=Path)
    a.add_argument('--smoke',action='store_true');args=a.parse_args()
    if args.smoke:run(**vars(args));raise SystemExit
    args.root.mkdir(exist_ok=False)
    try:run(**vars(args))
    except Exception as error:log(args.root,'failed',error=str(error)[:350]);raise
