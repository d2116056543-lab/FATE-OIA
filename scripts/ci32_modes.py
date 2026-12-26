"""Check the positive-mode hypothesis on frozen single-model outputs, without test labels."""
import argparse
import json
from pathlib import Path

import numpy as np
import ci30_audit as audit
from ci30_predicate import logit, sigmoid, signed_readout


def positive_modes(y):
    a=y[:,:4].astype(bool)
    named=np.stack([y[:,ix].any(1) for ix in (slice(5,7),slice(11,13),slice(13,16),slice(16,19))],1)
    secondary=np.zeros_like(a)
    secondary[:,0]=y[:,4]
    secondary[:,1]=y[:,7:11].any(1)
    modes=np.stack((a&named,a&(~named|secondary)),2)
    np.testing.assert_array_equal(modes.any(2),a)
    return modes


def load(root):
    def read(f): return json.loads(f.read_bytes())
    path=root/'ci29_single_pilot01'
    p=read(path/'manifest.json'); done=read(path/'COMPLETE.json')
    alt=read(root/'ci29_single_pilot02'/'manifest.json')
    audit.require(done['exact'] and done['parent']==p['parent']==audit.PILOT and p['mirror']==.25,'Pilot only')
    audit.require(all(alt[k]==p[k] for k in ('parent','head_state','tau','prior','mirror')),'Mixed parent')
    data=[]
    for name,n in (('cal.npz',1312),('outer.npz',3124)):
        audit.require(audit.sha(path/name)==done['files'][name],'Source changed')
        with np.load(path/name,allow_pickle=False) as f: d={k:f[k] for k in f.files}
        audit.require(len(set(d['names']))==n and np.array_equal(d['tau'],p['tau']),'Wrong fold')
        d['base']=signed_readout(d['z'],d['flip'],alt['edges'],alt['prior'])
        d['initial']=signed_readout(d['z'],d['flip'],alt['edges'],alt['prior'],mode='mirror_only')
        d['y']=d['y'].astype(bool)
        data.append(d)
    audit.require(not set(data[0]['group'])&set(data[1]['group']),'Source leakage')
    return data


def stage_zero(d):
    y=d['y']; mode=positive_modes(y); margin=d['base'][:,:4]-logit(d['tau'][:4])
    miss=margin<0; near=np.abs(margin)<=1.
    n,idx=np.unique(d['group'],return_inverse=True)[0].size,np.unique(d['group'],return_inverse=True)[1].reshape(-1)
    def group(v): return np.bincount(idx,weights=v.sum(1),minlength=n)
    def stats(s):
        count=int(s.sum()); failed=int((miss&s).sum()); bound=int((near&s).sum()); fn=int((near&miss&s).sum())
        return dict(n=count,fn=failed,near=bound,near_fn=fn,recall=1-failed/count if count else None,
                    conditional_fnr=fn/bound if bound else None,boundary_miss_share=fn/count if count else None)
    def compare(x,b):
        # Report both the proportion of positives missed near the boundary and FNR among near positives.
        mat=np.stack([group(t) for s in (x,b) for t in (s,near&s,near&miss&s,miss&s)],axis=1)
        rng=np.random.default_rng(32026); out=[]
        for _ in range(32):
            z=rng.multinomial(n,np.full(n,1./n),size=125)@mat
            def rates(c):
                t,h,a,r=z[:,c:c+4].T
                with np.errstate(divide='ignore',invalid='ignore'): return np.c_[a/t,a/h,r/t]
            out.append(rates(0)-rates(4))
        return np.nanpercentile(np.concatenate(out),[2.5,97.5],axis=0).T.tolist()
    result={}
    for name,ix in [('forward',[0]),('stop',[1]),('sides',[2,3])]:
        first,second=mode[:,ix,0],mode[:,ix,1]
        def expand(v):
            arr=np.zeros_like(miss); arr[:,ix]=v; return arr
        groups={k:expand(v) for k,v in [('first_only',first&~second),('second_only',second&~first),('both',first&second)]}
        result[name]={k:stats(s) for k,s in groups.items()}
        x=groups['second_only']; ref=groups['first_only'] if name=='sides' else groups['both']
        if name=='stop': x=x|groups['first_only']
        if ref.any(): result[name]['difference_ci']=compare(x,ref)
    missing=~y[:,13:19].reshape(len(y),2,3).any(2) & ~y[:,19:25].reshape(len(y),2,3).any(2)
    prediction=(margin[:,:2]>=0).astype(int)@np.array([1,2]); flow={}
    for i in range(4):
        mask=missing&(prediction[:,None]==i)
        target=y[:,2:4][mask]; p=sigmoid(d['base'][:,2:4])[mask]
        if len(p): flow[str(i)]=dict(n=len(p),rate=float(target.mean()),mean_p=float(p.mean()),
                                     residual=float((target-p).mean()))
    return dict(groups=result,missing_by_predicted_forward_plus_twice_stop=flow,
                ci_order=['boundary_miss_share','conditional_fnr','overall_fnr'])


if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,required=True)
    root=ap.parse_args().root
    cal,outer=load(root)
    report=dict(cal=stage_zero(cal),outer=stage_zero(outer),parent=audit.PILOT)
    audit.save(root/'ci32_modes_check.json',report)
    print(json.dumps(report['outer'],indent=1))
