"""One RGB pass: change a predicate's query, NOT its direct score; inspect unread tokens."""
import argparse
import math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

from ci33_arbitrate_rgb import setup, probe, model, image, WEIGHT, PARENT, digest_state, log, atomic
from ci33_ground_verify import load, digest, read, audit, check, OWNER
from fate_oia.engine.ci27_replay import atomic_npz


PLAN=dict(parts=['cal','outer'],n=[1312,3124],batch=5,mirror=.25,cache=False,uses_development=False,
          primary='outside',budget=96,half=48,folds=5,seed=13051,delta_auc=.01,ridge=32.,
          probe_ridge_per_row=.25,readout='unmodified pilot',
          diagnostic='single-cell signed votes inside and outside the selected 96; action-conditional readout',
          paths=['live_minus_unrouted','direct_at_unrouted','query_at_removed','direct_at_live'])


@torch.no_grad()
def extract(p,rgb):
    raw=image.encode(p,rgb);field,local,aux,_,_=model.predict(p.mod,p.net,raw,'live')
    d=p.net['detail'];f=p.net['field'];owner=torch.as_tensor(OWNER,device=rgb.device)
    key,v=d.kv(raw.flatten(1,2)).chunk(2,-1);dim=v.shape[-1]
    key=F.layer_norm(key+d.pos(f.geo),(dim,));v=F.layer_norm(v,(dim,));avg=v.mean(1,keepdim=True);vc=v-avg
    c,h,hr,aa=(aux[k] for k in ('c','h','hr','aa'))
    role=torch.cat((d.role[0](hr[:,:15]),d.role[1](hr[:,15:])),1)
    live=c[:,owner];co=live-role*local['z'][:,4:].sigmoid().unsqueeze(-1)
    q=F.layer_norm(d.aq[owner]+d.cond(co),(dim,));s=q@key.transpose(1,2)/math.sqrt(dim)
    val,ix=s.topk(96,-1);loo=torch.zeros_like(s).scatter_(2,ix,val.softmax(-1));h0=loo@vc
    def readout(x,vh):
        u=d.path[0](vh)+d.path[1](x)+d.path[2](vh*d.path[3](x).tanh())
        return (F.gelu(F.layer_norm(u,(dim,)))*d.aout[owner]).sum(-1)
    hh=h[:,owner];a=readout(live,hh);b=readout(co,hh);e=readout(co,h0);r=readout(live,h0)
    # Both routes end at the same finite deletion. The two mixed terms need not agree.
    paths=torch.stack((a-r,r-e,b-e,a-b),-1)
    torch.testing.assert_close(paths[...,:2].sum(-1),paths[...,2:].sum(-1),rtol=1.e-5,atol=2.e-6)
    # Cross-check the local marginal log-odds identity against a full 16-state pass.
    if len(rgb):
        base=local['energy'];st=f.states
        original=p.mod.addon.marginal(base,st)
        for j in (9,12,15,18):
            m=OWNER[j];changed=base-(a-r)[:,j,None]*st[:,m]
            delta=original[:,m]-p.mod.addon.marginal(changed,st)[:,m]
            torch.testing.assert_close(delta,(a-r)[:,j],rtol=1.e-4,atol=2.e-5)
    vote=F.gelu(F.layer_norm(d.path[0](vc),(dim,)))@d.aout[2:4].T
    vote=vote.transpose(1,2);selected=aa[:,2:4]>0
    check((selected.sum(-1)==96).all(),'Wrong support')
    inside=vote.masked_select(selected).reshape(len(v),2,96)
    outside=vote.masked_select(~selected).reshape(len(v),2,3504)
    def poles(x):
        return torch.stack([x.topk(48,-1,largest=k).values.mean(-1) for k in (True,False)],-1)
    # Fixed dispersed positions provide an equal-size contrast to learned selection.
    fixed=vote.index_select(-1,torch.linspace(0,3599,96,device=v.device).round().long())
    geom=torch.stack((c[:,2:4].norm(dim=-1),F.cosine_similarity(c[:,2:4],h[:,2:4],dim=-1),
                      F.cosine_similarity(d.path[0](h[:,2:4]),d.path[1](c[:,2:4]),dim=-1)),2)
    out=dict(views=local['z'],paths=paths,disc=aux['disc'][:,2:4],inside=poles(inside),
             outside=poles(outside),fixed=poles(fixed),geometry=geom,
             bulk=torch.stack((vote.mean(-1),vote.std(-1)),-1))
    # A streaming linear diagnostic only. Never store or export the visual representations.
    native=torch.stack((hr[:,9:15],hr[:,9:15]-avg),1)
    x,y=native.chunk(2);features=.75*x+.25*y[:,:,[3,4,5,0,1,2]]
    return {k:torch.stack(x.chunk(2),1).cpu().numpy() for k,x in out.items()},features.double()


def run(data, root, smoke):
    torch.set_num_threads(3);torch.set_float32_matmul_precision('high')
    ds,_,cal,outer,truth,g=probe.prepare(data);check(not set(g[cal])&set(g[outer]),'Source leak')
    p=setup(data,data/'ci33_mid01');p.net.requires_grad_(True);ref=data/'ci33_ground01'
    files=['ci33_polar_rgb.py','ci33_witness.py','ci33_query_probe.py','ci33_ground_rgb.py','ci33_path_audit.py']
    m=dict(plan=PLAN,weight=WEIGHT,origin=audit.sha(ref/'COMPLETE.json'),backbone=digest_state(p.backbone.state_dict()),
           code={k:audit.sha(Path(__file__).with_name(k)) for k in files},split=read(data/'ci33_local_rgb.json')['split'])
    m['identity']=digest(m);results={};xtx=0;xty=0;coef=None
    if not smoke:
        root.mkdir(exist_ok=False);atomic(root/'manifest.json',m);log(root,'init',identity=m['identity'])
    for part,ids in [('cal',cal),('outer',outer)]:
        old=load(data,ref,part);names=[ds.samples[k].file_name for k in ids];n=0;rows={}
        np.testing.assert_array_equal(old['names'],names);np.testing.assert_array_equal(old['y'],truth[ids])
        with np.load(ref/(part+'.npz'),allow_pickle=False) as a:
            np.testing.assert_array_equal(a['names'],names);views=a['views'];stats=a['stats']
        for batch,ix in probe.batches(ds,ids,PLAN['batch'],0):
            out,features=extract(p,batch['image'].cuda());idx=slice(n,n+len(ix));n+=len(ix)
            np.testing.assert_array_equal(out['views'],views[idx])
            np.testing.assert_allclose(out['paths'][...,2:],stats[idx][...,[10,9]],rtol=1.e-5,atol=2.e-6)
            x=torch.cat((torch.ones_like(features[...,:1]),features),-1).permute(1,2,0,3)
            if part=='cal':
                t=torch.as_tensor(truth[ix,13:19],device=x.device,dtype=x.dtype).T[None,:,:,None]
                xtx=xtx+x.transpose(-2,-1)@x;xty=xty+x.transpose(-2,-1)@t
            else:
                out['probe']=(x@coef).squeeze(-1).permute(2,0,1).cpu().numpy()
            if smoke:
                print('POLAR_OK',out['paths'].shape,x.shape,'exact views and LOO agreement',flush=True);return
            for k,v in out.items():rows.setdefault(k,[]).append(v)
            if n in (5,len(ids)) or n%250==0:log(root,part,n=n,peak_mb=torch.cuda.max_memory_reserved()//2**20)
        if part=='cal':
            reg=torch.eye(129,device=x.device,dtype=x.dtype)*PLAN['probe_ridge_per_row']*n;reg[0,0]=0
            coef=torch.linalg.solve(xtx+reg,xty);check(coef.isfinite().all(),'Probe convergence')
        check(n==len(ids) and digest_state(p.net.state_dict())==WEIGHT and digest_state(p.backbone.state_dict())==m['backbone'],'Drift')
        h=atomic_npz(root/(part+'.npz'),names=np.asarray(names),y=truth[ids].astype(bool),**{k:np.concatenate(v) for k,v in rows.items()})
        results[part]=dict(n=n,sha=h,exact=True);print(part,results[part],flush=True)
    atomic(root/'COMPLETE.json',dict(identity=m['identity'],results=results));log(root,'complete',identity=m['identity'])


if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('--data',type=Path,required=True);arg.add_argument('--root',type=Path,required=True)
    arg.add_argument('--smoke',action='store_true');run(**vars(arg.parse_args()))
