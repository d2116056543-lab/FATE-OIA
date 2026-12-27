"""Streaming, single-head residual probes. Never save a per-image feature matrix."""
import argparse
from pathlib import Path

import numpy as np
import torch
from ci33_sbef_rgb import (setup, probe, model, image, WEIGHT, digest_state, log, atomic, digest,
                           read, audit, check, dec, archive, atomic_npz, file_sha256)
from ci33_query_factor_rgb import pair
from ci33_witness import OWNER


ARMS=['cross','scores','own','scene','margin','polarity']
PLAN=dict(fit=11646,outer=3124,cal=0,development=False,arms=ARMS,primary='cross',micro=5,
          fit_step='one damped Newton step on logistic residual with frozen deployed offset',
          ridge_trace=.01,clip=1.5,center='profile out intercept, do not deploy class shifts',
          mirror=.25,cache=False,shared_side=True,neutral_seed=333408,coarse_bins=8,
          admission='equal TP +8, common silent net +12, front FP and side FP/FN all improve; '
                    'wins >=5 vs own and >=6 vs neutral, one-sided prefix p<.05 for both; '
                    'both macro scores nondecreasing, abs action rate drift <=.0015')
PI=[0,1,3,2]


def masks():
    own=np.asarray(OWNER)[None,:]==np.arange(4)[:,None]
    longitudinal=np.arange(21)<9
    # The two slots denote longitudinal and lateral source groups respectively.
    m=np.stack((~own&longitudinal,~own&~longitudinal),1)
    check(m.sum()==63 and not np.any(m.sum(1)!=~own),'Partition')
    check(np.array_equal(m,m[PI][:,:,dec.SIDE]),'Mirror pairing')
    return m,own


def merge(x):
    a,b=x.chunk(2)
    return .75*a+.25*b[:,PI]


def design(hr,r,h,scene,z):
    m,own=masks()
    cross=torch.as_tensor(m,device=r.device);inside=torch.as_tensor(own,device=r.device)
    gate=r.double().sigmoid()[:,None,:]
    w=gate*(~inside)
    w=w/(1.+w.sum(-1,keepdim=True))
    pools=(w[:,:,None,:]*cross).flatten(1,2)@hr.double()
    w0=inside*gate
    inner=w0/(1.+w0.sum(-1,keepdim=True))
    sign=torch.arange(21,device=r.device)<15
    support=(inner*sign)@hr.double();limit=(inner*~sign)@hr.double()
    # Align scalar identities as well as actions. Front probes cannot learn a left/right bias.
    scores=r.double()[:,None,:]*(~inside)
    lateral=scores[:,:,dec.SIDE.tolist()]
    scores=torch.cat(((scores[:,:2]+lateral[:,:2])/2,scores[:,2:3],lateral[:,3:]),1)
    out=dict(cross=pools.reshape(len(r),4,-1),scores=scores,
             own=torch.cat((support+limit,h.double()),2),scene=scene.double()[:,None].expand(-1,4,-1),
             margin=z.double().unsqueeze(-1),polarity=torch.cat((support,limit),2))
    return {k:merge(v) for k,v in out.items()}


class Newton:
    """Accumulate the exact score and Fisher matrix at the reference model, never RGB features."""
    def __init__(self):
        self.n=0
        self.stats={}
        self.params={}

    def add(self,x,y,offset):
        self.n+=len(y)
        p=offset.double().sigmoid();var=p*(1.-p);res=y.double()-p
        for k,a in x.items():
            a=torch.nn.functional.pad(a.double().transpose(0,1),(1,0),value=1.)
            xx=a.transpose(1,2)@(a*var.T.unsqueeze(-1))
            xy=a.transpose(1,2)@res.T.unsqueeze(-1)
            self.stats[k]=self.stats.get(k,0)+torch.cat((xx,xy),-1)

    def fit(self):
        for k,b in self.stats.items():
            # Both lateral actions use the same slope in action-relative coordinates.
            b=torch.cat((b[:2],b[2:].sum(0,keepdim=True)))
            mu=b[:,0,1:-1]/b[:,0,:1]
            h=b[:,1:,1:]-mu[:,:,None]*b[:,:1,1:]
            lam=PLAN['ridge_trace']*h[:,:,:-1].diagonal(dim1=1,dim2=2).sum(1)
            check((lam>0).all(),'Degenerate probe: '+k)
            reg=lam[:,None,None]*torch.eye(mu.shape[1],dtype=b.dtype,device=b.device)
            w=torch.linalg.solve(h[:,:,:-1]+reg,h[:,:,-1:]).squeeze(-1)
            bias=-(mu*w).sum(1)
            check(torch.isfinite(w).all() and torch.isfinite(bias).all(),'Invalid readout')
            self.params[k]=(w[[0,1,2,2]],bias[[0,1,2,2]])
            if k=='margin':self.intercept=(b[:,0,-1]/b[:,0,0])[[0,1,2,2]]
        self.stats.clear()

    def apply(self,x,hr):
        out={k:(x[k]*w).sum(2)+b for k,(w,b) in self.params.items()}
        # For negative controls only: dot products let us swap the full visual content
        # while keeping every recipient's own confidence, with no saved embedding.
        w,b=self.params['cross']
        coef=w.reshape(4,2,-1)
        out['projection']=pair(hr.double()@coef.reshape(8,-1).T).transpose(2,3)
        out['intercept']=self.intercept.expand_as(out['cross'])
        return out


@torch.no_grad()
def run(data,root,smoke):
    torch.set_num_threads(3);torch.set_float32_matmul_precision('high')
    ds,fit,cal,outer,y,g=probe.prepare(data)
    check(not set(g[fit])&(set(g[cal])|set(g[outer])) and not set(g[cal])&set(g[outer]),'Split leak')
    old=archive(data,data/'ci33_lift01','outer')
    np.testing.assert_array_equal([ds.samples[i].file_name for i in outer],old['names'])
    p=setup(data,data/'ci33_mid01');p.net.requires_grad_(True)
    paths=['ci33_ctv_rgb.py','ci33_witness.py','ci33_sbef_rgb.py','ci33_arbitrate_rgb.py',
           'ci33_query_probe.py','ci33_image.py','ci33_lift_verify.py','ci30_predicate.py','ci33_mid_probe.py']
    meta=dict(plan=PLAN,parent=old['source'],weight=WEIGHT,backbone=digest_state(p.backbone.state_dict()),
              split=[digest(list(q)) for q in (fit,cal,outer)],code={k:audit.sha(Path(__file__).with_name(k)) for k in paths})
    meta['identity']=digest(meta)
    print('identity',meta['identity'],flush=True)
    if not smoke:
        root.mkdir(exist_ok=False);atomic(root/'manifest.json',meta);log(root,'init',identity=meta['identity'])
    hashes=read(data/'ci27_scan01/data.json')['hashes'];spec=old['spec']
    head=Newton();rows={}
    for part,ids in [('fit',fit),('outer',outer)]:
        pos=0
        for batch,ix in probe.batches(ds,ids,PLAN['micro'],0):
            check(all(file_sha256(ds.samples[i].image_path)==hashes[i] for i in ix),'RGB hash')
            raw=image.encode(p,batch['image'].cuda())
            f,local,aux,_,_=model.predict(p.mod,p.net,raw,'live')
            check((aux['aa'].gt(0).sum(-1)==96).all() and (aux['ar'].gt(0).sum(-1)==48).all(),'Budget')
            v=pair(local['z']).cpu().numpy()
            offset=dec.signed_readout(v[:,0],v[:,1],spec['edges'],spec['prior'])[:,:4]
            hr=aux['hr'];r=local['z'][:,4:]
            kv=p.net['detail'].kv(raw.flatten(1,2)).chunk(2,-1)[1]
            scene=torch.nn.functional.layer_norm(kv,(128,)).mean(1)
            x=design(hr,r,aux['h'],scene,local['z'][:,:4])
            if part=='fit':
                head.add(x,torch.as_tensor(y[ix,:4],device='cuda'),torch.as_tensor(offset,device='cuda'))
            else:
                np.testing.assert_array_equal(v,old['views']['live'][pos:pos+len(ix)])
                np.testing.assert_allclose(offset,old['live'][pos:pos+len(ix),:4],rtol=0,atol=1.e-12)
                obs=head.apply(x,hr);obs.update(live=pair(local['z']),coarse=pair(f['z'][:,:4]))
                for k,t in obs.items():rows.setdefault(k,[]).append(t.cpu().numpy())
            pos+=len(ix)
            if smoke:break
            if pos==5 or pos%500==0 or pos==len(ids):
                log(root,part,n=pos,peak=torch.cuda.max_memory_reserved()//2**20)
                print(part,pos,flush=True)
        check(smoke or pos==PLAN[part],'Incomplete loop')
        if part=='fit':
            check(head.n==pos,'Fit mismatch');head.fit()
    if smoke:
        print('CTV_SMOKE_OK',len(rows),pos);return
    check(digest_state(p.net.state_dict())==WEIGHT and digest_state(p.backbone.state_dict())==meta['backbone'] and
          all(t.grad is None for t in p.net.parameters()),'Model drift')
    params={k+'_'+tag:a.cpu().numpy() for k,(w,b) in head.params.items() for tag,a in [('w',w),('b',b)]}
    h=atomic_npz(root/'outputs.npz',names=old['names'],**params,**{k:np.concatenate(v) for k,v in rows.items()})
    atomic(root/'COMPLETE.json',dict(identity=meta['identity'],sha=h,n=pos,fit=head.n))
    log(root,'complete',identity=meta['identity'])


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True)
    ap.add_argument('--root',type=Path,required=True);ap.add_argument('--smoke',action='store_true')
    run(**vars(ap.parse_args()))
