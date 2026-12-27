"""Frozen-head fit split diagnostic. Folds cross-fit the residual probe, NOT the parent model."""
import argparse
from pathlib import Path
import numpy as np
from ci33_claim import PLAN
from ci33_claim_rgb import validate, rgb
from ci33_mid_probe import prepare, audit, check, read, object_sha256, atomic
from ci30_predicate import PI, sigmoid
from ci33_pivot_verify import marginal, decode


def load(data, root, part):
    ds, fit, cal, outer, y, g = prepare(data); ids = dict(fit=fit,cal=cal,outer=outer)[part]
    d=root/part; m=read(d/'manifest.json'); e=read(d/'COMPLETE.json'); n=len(ids)
    names=[ds.samples[i].file_name for i in ids]
    check(m['identity']==e['identity']==object_sha256({k:v for k,v in m.items() if k!='identity'}) and
          m['weights']==rgb.WEIGHT and m['part']==part and m['plan']==PLAN and
          e['n']==m['n']==n and m['order']==object_sha256(names) and
          m['scan']==audit.sha(data/'ci27_scan01/data.json') and not list(d.glob('*.part')) and
          e['manifest']==audit.sha(d/'manifest.json') and e['sha']==audit.sha(d/'scores.npz') and
          all(audit.sha(Path(__file__).with_name('ci33_'+k+'.py'))==v for k,v in m['scripts'].items()),'Provenance')
    with np.load(d/'scores.npz',allow_pickle=False) as f:
        np.testing.assert_array_equal(f['names'], names); t={k:f[k] for k in f.files if k!='names'}
    validate(t,n); np.testing.assert_allclose(marginal(t['energy'].astype(float)),t['views'][:,:,:4],rtol=0,atol=1e-5)
    check(len(e['blocks'])==(n+599)//600, 'Incomplete journal')
    for j,sha in enumerate(e['blocks']):
        block=d/f'block_{j:02d}.npz'
        check(sha==audit.sha(block) and read(block.with_suffix('.json'))==dict(id=m['identity'],offset=j*600,sha=sha),'Corrupt block')
        with np.load(block,allow_pickle=False) as f:
            for k in t:np.testing.assert_array_equal(f[k],t[k][j*600:(j+1)*600])
    return t, y[ids].astype(bool), g[ids], e['sha']


def restore(data, t):
    from ci33_pivot_rgb import trial
    a=data/'ci29_ci33bpe01/COMPLETE.json';check(audit.sha(a)==trial.RECEIPT, 'Moment weights')
    par=read(a)['params']['bipolar'];mu,coef=[np.asarray(par[k])[13:,1::2] for k in ('mean','coef')]
    spec=read(data/rgb.PARENT/'joint_replay.json')['spec']; v=t['views'];b=t['moments']
    mixed=.75*b[:,0]+.25*b[:,1,PI]; dx=(((mixed[:,13:,1:3]-mu)*coef).sum(-1)).clip(-1.5,1.5)
    return decode(v,spec,dx), mixed, dx, spec


def design(t):
    vals = {}
    for key, perm in [('act',PI[:4]),('exp',PI[4:]-4)]:
        x=t[key]; native=x[:,0]; mirror=x[:,1][:,:,perm]
        vals[key]=.75*native+.25*mirror
    return vals


def stats(x):
    return dict(q=np.quantile(x,[.1,.5,.9],axis=0).tolist(),sd=x.std(0).tolist(),nonzero=(x>0).mean(0).tolist())


def geometry(x):
    a=x['act'][:,0,:,:2];r=x['exp'][:,0,:,:3];overlap=a.sum(-1);exclusive=r[:,:,0]
    def bad(t):
        mid=np.median(t,0);return (mid<PLAN['min_overlap'])|(mid>PLAN['max_overlap'])
    bad_a=bad(overlap);bad_r=bad(exclusive)|(exclusive.std(0)<PLAN['min_spread'])
    return dict(act=stats(np.concatenate([a,1-overlap[...,None]],2)),exp=stats(np.concatenate([r,(1-r[:,:,:2].sum(2))[...,None]],2)),
                overlap=stats(overlap),exclusive=stats(exclusive),bad_a=np.flatnonzero(bad_a).tolist(),
                bad_r=np.flatnonzero(bad_r).tolist(),eligible=bool(bad_a.sum()<=2 and bad_r.sum()<=10))


def residual(x, z, moments):
    # Use a rank-revealing solve: plus/minus log moments and variance can be nearly collinear.
    out=[]
    for j in range(z.shape[1]):
        u=np.column_stack((np.ones(len(z)),z[:,j],moments[:,j])); v=x[:,j]
        e=v-u@np.linalg.lstsq(u,v,rcond=None)[0];var=v.var(0)
        out.append(np.divide((e**2).mean(0),var,out=np.zeros_like(var),where=var>1.e-24))
    return np.asarray(out)


def pair_ap(y, score, groups):
    # Tie-aware average precision and concordance. Exclude same-prefix pairs from concordance.
    o=np.argsort(-score,kind='stable'); hits=y[o].astype(int); s=score[o]; end=np.r_[s[1:]!=s[:-1],True]
    tp=np.cumsum(hits)[end]; size=np.arange(1,len(s)+1)[end];pos=np.diff(np.r_[0,tp]); neg=np.diff(np.r_[0,size-tp])
    check(0<tp[-1]<len(s),'Degenerate label')
    ap=(pos*(tp/size)).sum()/tp[-1]; total=float(tp[-1]*(len(s)-tp[-1]))
    win=float((neg*(tp-.5*pos)).sum());u,v=groups
    ok=y[u]&~y[v];d=score[u[ok]]-score[v[ok]];total-=len(d);win-=float((d>0).sum()+.5*(d==0).sum())
    check(total>0, 'Only same-source pairs');return [float(ap),win/total]


def folds(g):
    keys,ix=np.unique(g,return_inverse=True);ix=ix.reshape(-1);k=PLAN['folds']
    f=np.random.default_rng(PLAN['seed']).permutation(len(keys))[ix]%k
    order=np.argsort(ix);_,start,count=np.unique(ix[order],return_index=True,return_counts=True)
    pairs=[(i,j) for a,n in zip(start,count) if n>1 for i in order[a:a+n] for j in order[a:a+n] if i!=j]
    return f, np.asarray(pairs,dtype=int).reshape(-1,2).T


def crossfit(t, z, y, f, perm):
    # Fixed one-step logistic ridge on standardized covariances; no intercept or tuning.
    delta=np.zeros_like(z,dtype=float)
    for k in range(5):
        valid=f==k;train=~valid
        for j,r in enumerate(perm):
            if r<j:continue
            cols=[j] if r==j else [j,r]
            x=t[train][:,cols].reshape(-1,t.shape[2]);p=sigmoid(z[train][:,cols]).ravel();target=y[train][:,cols].ravel()
            mu=x.mean(0);sd=x.std(0).clip(1e-9);x=(x-mu)/sd
            h=x.T@((p*(1-p))[:,None]*x);w=np.linalg.solve(h+.01*len(p)*np.eye(x.shape[1]),x.T@(target-p))
            for col in cols:
                v=(t[valid,col]-mu)/sd@w; delta[valid,col]=.5*np.tanh(v/.5)
    return z+delta


def run(data,root):
    t,y,g,sha=load(data,root,'fit');z,b,dx,spec=restore(data,t);x=design(t);geo=geometry(x)
    f,pairs=folds(g);res={};gate={'geometry':geo['eligible']};check(len(y)==11646,'Invalid split')
    for key,sl,perm in [('act',slice(0,4),PI[:4]),('exp',slice(4,None),PI[4:]-4)]:
        d=x[key];h=d.shape[-1]//2;z0=z[:,sl];truth=y[:,sl];real=d[:,0,:,h:]
        rem=residual(real,z0,b[:,sl]);med=float(np.median(rem));gate[key+'_residual']=med>=PLAN['min_residual']
        q={};report=dict(residual=rem.tolist(),median=med,below_15=np.argwhere(rem<.15).tolist())
        # These are diagnostic scores, not a deployed head. No outer-split predictions here.
        for arm,arr in [('original',None),('claim',real),('role',d[:,1,:,h:]),('perm',d[:,2,:,h:]),('mass',d[:,0,:,:h])]:
            s=z0 if arr is None else crossfit(arr,z0,truth,f,perm)
            vals=np.asarray([pair_ap(truth[:,j],s[:,j],pairs) for j in range(s.shape[1])]);v=s-z0
            q[arm]=dict(mean=vals.mean(0).tolist(),each=vals.tolist(),change=float(abs(v).mean()),
                        share=float((v.mean(0)**2).sum()/max(1e-30,(v**2).mean(0).sum())))
        gate[key+'_patch']=bool(np.all(np.array(q['claim']['mean'])>q['perm']['mean']))
        report['scores']=q;res[key]=report
        print(key, 'residual', med, 'AP/concordance', {k:v['mean'] for k,v in q.items()},flush=True)
    result=dict(source=sha,geometry=geo,probes=res,folds=np.bincount(f).tolist(),prefixes=len(set(g)),
                same_prefix_pairs=pairs.shape[1],gates=gate,code=audit.sha(Path(__file__)),
                scope='frozen parent saw fit labels; folds isolate scalar probes only; no held-out labels or training claims')
    result['pass']=all(gate.values());print('bad',geo['bad_a'],geo['bad_r'],'gates',gate,flush=True)
    atomic(root/'fit'/'screen.json',result)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);ap.add_argument('--root',type=Path,required=True)
    run(**vars(ap.parse_args()))
