"""SVCC preflight: separate role / gate and test image-only predicate content without feature archives."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from ci33_sbef_rgb import (setup, probe, model, image, WEIGHT, digest_state, log, atomic, digest,
                           read, audit, check, dec, archive, atomic_npz, file_sha256)
from ci33_query_factor_rgb import intervention, pair
import ci33_increment as route


PLAN=dict(arms=['live','role','gate','both','zero_role','zero_both'],fit=11646,outer=3124,
          cal_used=False,development=False,batch=5,cache=False,mirror=.25,
          reference='per-view fit means, zero inputs for separate sensitivity check',
          probes=['bias','mismatch','scene'],ridge_trace=.01,truth='training reasons only',
          primary='role',decision='role requires both macros nonnegative, +5 action quota, >=0 reason quota, '
                   'absolute action rate <=.0015, action quota p<.05. Otherwise retain original paths.',
          units='visual probe: within same action+count, match label identity vs cyclic and global reads',
          visual_gate='within-bucket AP lift over both controls with positive paired prefix interval')


def features(p,raw):
    m,f=p.net['detail'],p.net['field']
    k,v=m.kv(raw.flatten(1,2)).chunk(2,-1)
    k,v=route.norm(k+m.pos(f.geo)),route.norm(v)
    q=route.norm(m.rq.bias.view(21,128)).expand(len(k),-1,-1)
    h,a=route.old.read(q,k,v,48)
    check((a.gt(0).sum(-1)==48).all(),'Pure budget')
    return dict(bias=h,mismatch=h.unflatten(1,(7,3)).roll(1,2).flatten(1,2),
                scene=v.mean(1,keepdim=True).expand_as(h))


class Ridge:
    """Store only per-label normal equations. One 128-D linear score per label and control."""
    def __init__(self):
        self.n=0
        self.gram={}
        self.cross={}
        self.weights={}

    def add(self,x,y):
        self.n+=len(y)
        for k,v in x.items():
            f=F.pad(v.double().transpose(0,1),(1,0),value=1.)
            self.gram[k]=self.gram.get(k,0)+f.transpose(1,2)@f
            self.cross[k]=self.cross.get(k,0)+f.transpose(1,2)@y.double().T.unsqueeze(-1)

    def fit(self):
        for k,s in self.gram.items():
            check((s[:,0,0]==self.n).all(),'Unbalanced pilot')
            center=s[:,1:,1:].diagonal(dim1=1,dim2=2).sum(-1)-s[:,0,1:].square().sum(-1)/self.n
            lam=PLAN['ridge_trace']*center
            check((lam>0).all(),'Constant input')
            penalty=torch.eye(s.size(1),device=s.device,dtype=s.dtype)
            penalty[0,0]=0.
            w=torch.linalg.solve(s+lam[:,None,None]*penalty,self.cross[k]).squeeze(-1)
            check(w.isfinite().all(),'Non-finite readout')
            self.weights[k]=w
        self.gram.clear()
        self.cross.clear()

    def predict(self,x):
        return {'probe_'+k:(F.pad(x[k].double(),(1,0),value=1.)*w).sum(-1) for k,w in self.weights.items()}


def context(m,h,r):
    role=torch.cat((m.role[0](h[:,:15]),m.role[1](h[:,15:])),1)
    own=route.old.mapping('paired',h.device)
    return F.one_hot(own,4).float().T@(role*r.detach().sigmoid().unsqueeze(-1))


def hybrids(p,raw,mean):
    m=p.net['detail']
    s=route.extract(p.mod,p.net,raw,False)
    check(torch.equal(context(m,s['hr'],s['r']),s['c']),'Context mismatch')
    local,aux,_,_=route.read(p.mod,p.net,s,s['live'])
    out={'live':local['z']}
    for tag,ref in [('',mean),('zero_',torch.zeros_like(mean))]:
        handle=intervention(m,ref,'without_peers')
        try:
            alt=route.extract(p.mod,p.net,raw,False)
        finally:
            handle.remove()
        check(torch.equal(s['field']['z'],alt['field']['z']),'Field drift')
        out[tag+'local_r']=alt['r']
        out[tag+'changed_r']=(s['ar'].gt(0)&alt['ar'].eq(0)).sum(-1).byte()
        for branch in (['role','gate','both'] if not tag else ['role','both']):
            c=context(m,alt['hr'] if branch!='gate' else s['hr'],alt['r'] if branch!='role' else s['r'])
            if branch=='both': check(torch.equal(c,alt['c']),'Joint context')
            q=route.norm(m.aq+m.cond(c))
            v,a,_,_=route.read(p.mod,p.net,dict(s,c=c),q)
            check(torch.equal(v['z'][:,4:],local['z'][:,4:]) and (a['aa'].gt(0).sum(-1)==96).all(),'Untargeted path')
            out[tag+branch]=v['z'][:,:4]
            out[tag+branch+'_changed']=(aux['aa'].gt(0)&a['aa'].eq(0)).sum(-1).byte()
    return out


@torch.no_grad()
def run(data,root,smoke):
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision('high')
    ds,fit,cal,outer,y,g=probe.prepare(data)
    check(not set(g[fit])&(set(g[cal])|set(g[outer])),'Split leak')
    old=archive(data,data/'ci33_lift01','outer')
    np.testing.assert_array_equal([ds.samples[i].file_name for i in outer],old['names'])
    np.testing.assert_array_equal(y[outer],old['y'])
    p=setup(data,data/'ci33_mid01')
    p.net.requires_grad_(True)
    meta=dict(plan=PLAN,parent=old['source'],weight=WEIGHT,backbone=digest_state(p.backbone.state_dict()),
              split=[digest(list(q)) for q in (fit,cal,outer)],code={k:audit.sha(Path(__file__).with_name(k)) for k in
              ['ci33_svcc_rgb.py','ci33_query_factor_rgb.py','ci33_witness.py','ci33_increment.py','ci33_sbef_rgb.py',
               'ci33_arbitrate_rgb.py','ci33_query_probe.py','ci33_image.py','ci33_lift_verify.py']})
    meta['identity']=digest(meta)
    if not smoke:
        root.mkdir(exist_ok=False)
        atomic(root/'manifest.json',meta)
        log(root,'init',identity=meta['identity'])
    hashes=read(data/'ci27_scan01/data.json')['hashes']
    heads=Ridge()
    mu=torch.zeros(2,25,device='cuda',dtype=torch.double)
    rows={}
    for part,ids in [('fit',fit),('outer',outer)]:
        pos=0
        for batch,ix in probe.batches(ds,ids,5,0):
            check(all(file_sha256(ds.samples[i].image_path)==hashes[i] for i in ix),'RGB hash')
            raw=image.encode(p,batch['image'].cuda())
            x=features(p,raw)
            if part=='fit':
                mu+=pair(p.net['field'](raw)['z'].tanh()).double().sum(0)
                label=torch.as_tensor(y[ix,4:],device='cuda')
                heads.add(x,torch.cat((label,label[:,dec.SIDE.tolist()])))
            else:
                obs=hybrids(p,raw,mean.repeat_interleave(len(ix),0))
                obs.update(heads.predict(x))
                np.testing.assert_array_equal(pair(obs['live']).cpu().numpy(),old['views']['live'][pos:pos+len(ix)])
                for k,v in obs.items():rows.setdefault(k,[]).append(pair(v).cpu().numpy())
            pos+=len(ix)
            if smoke:break
            if pos==5 or pos%500==0 or pos==len(ids):log(root,part,n=pos,peak=torch.cuda.max_memory_reserved()//2**20)
        check(smoke or pos==PLAN[part],'Coverage')
        if part=='fit':
            check(heads.n==2*pos,'Fit count')
            heads.fit()
            mean=(mu/pos).float()
    if smoke:
        print('SVCC_PROBE_OK',meta['identity'],len(rows),pos)
        return
    check(digest_state(p.net.state_dict())==WEIGHT and digest_state(p.backbone.state_dict())==meta['backbone'] and
          all(t.grad is None for t in p.net.parameters()),'Model drift')
    h=atomic_npz(root/'outputs.npz',names=old['names'],mean=mean.cpu().numpy(),**{k:np.concatenate(v) for k,v in rows.items()})
    atomic(root/'COMPLETE.json',dict(identity=meta['identity'],sha=h,n=pos,fit=heads.n//2))
    log(root,'complete',identity=meta['identity'])


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',type=Path,required=True)
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--smoke',action='store_true')
    run(**vars(ap.parse_args()))
