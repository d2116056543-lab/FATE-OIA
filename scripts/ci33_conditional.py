"""Matched conditional odds on a frozen, single SplitRead. No development fitting."""
from pathlib import Path
import argparse
import json
import numpy as np
import ci30_predicate as layer
import ci30_audit as audit
from ci32_rank import pairs

H = {'cal': '88530a82a6adbd05e7a5ae09a59be7ea8a1ab1daf8210ebee11e29152a93bf85',
     'outer': '2c63063d2d45642fd87c355ee2d7f084bbc89e097497fb6bf98e0737c38041ae',
     'development': '6e3870db58e57154b71bd77255c09c4efc285ad46a15ca5c5f920ef35e6ab8f8'}
OBS = ('z', 'flip', 'glob', 'flip_glob', 'other', 'reverse', 'wrong', 'match')
FAMILIES = ((0,), (1,), (2,3), (4,5,6), (7,8,9,10,11,12), (13,14,15,16,17,18),
            (19,22), (20,23), (21,24))


def load(root, name):
    dev = name == 'development'
    path = root / ('ci29_single_full01' if dev else 'ci29_single_pilot01') / (name+'.npz')
    meta = root / ('ci29_single_full01' if dev else 'ci29_single_pilot02') / 'manifest.json'
    m = json.loads(meta.read_bytes())
    audit.require(audit.sha(path)==H[name] and m['parent']==(audit.FINAL if dev else audit.PILOT), 'Wrong archive')
    with np.load(path, allow_pickle=False) as f:
        d = {k:f[k] for k in f.files}
    n = {'cal':1312, 'outer':3124, 'development':4572}[name]
    audit.require(len(set(d['names']))==n and d['y'].shape==(n,25) and d['y'].dtype==bool and
                  all(Path(s).stem.split('_')[0]==g for s,g in zip(d['names'],d['group'])), 'Bad rows')
    audit.require(np.array_equal(m['reflect'],layer.PI) and np.array_equal(m['tau'],d['tau']) and
                  m['mirror']==.25 and m['single_model'] and not m['feature_cache'], 'Protocol')
    return {k:d[k].astype(float) for k in OBS}, m, d['y'], d['group'], d['names']


def observe(x, m):
    audit.require(set(x)==set(OBS) and all(np.isfinite(v).all() and v.shape==(len(x['z']),25)
                                           for v in x.values()),'Unexpected observations')
    z,f=x['z'],x['flip'][:,layer.PI]
    q=layer.signed_readout(z,x['flip'],m['edges'],m['prior'])
    raw=layer.signed_readout(z,x['flip'],m['edges'],m['prior'],mode='mirror_only')
    g=.75*x['glob']+.25*x['flip_glob'][:,layer.PI]
    local=.75*z+.25*f-g
    cross=.75*(z-x['other'])+.25*(f-x['reverse'][:,layer.PI])
    support=x['other']-x['wrong']
    return dict(q=q,p=layer.sigmoid(raw),margin=q-layer.logit(m['tau']),gap=f-z,loc=local,
                match=x['match'],contrast=support,swap=cross)


def features(d, j, mode):
    # Evidence is indexed by the queried action, not by the side of the image as a whole.
    p=d['p']; side=0 if j in (2,13,14,15,19,20,21) else 1
    if mode=='opposite': side=1-side
    a=2+side; r=13+3*side; b=19+3*side
    s=1-(1-p[:,r:r+3]).prod(1); v,l,t=p[:,b:b+3].T
    limited=1-(1-l)*(1-t); open_proxy=(1-limited)*(1-v)
    if j in (0,1) or 4<=j<=12:
        context=[*p[:,:2].T,*p[:,4:13].T,p[:,2:4].mean(1),p[:,2]*p[:,3]]
    else:
        context=[s,v,l,t,limited*s,v*s,l*t,open_proxy*p[:,0],limited*p[:,1],p[:,0],p[:,1],p[:,5],
                 p[:,6],p[:,11],p[:,5-a],*p[:,r:r+3].T]
        if j>=4: context.append(p[:,a])
    views=[d['gap'][:,j],abs(d['gap'][:,j]),d['loc'][:,j],d['swap'][:,j],d['contrast'][:,j],d['match'][:,j]]
    if mode=='views': vals=views
    elif mode=='logic': vals=context
    else: vals=context+views
    return np.stack(vals,1)


def project(d,j,mode,params=None):
    x=features(d,j,mode)
    u=np.tanh(d['margin'][:,j]/2)
    h=np.stack([np.ones_like(u),u,u**2,u**3],1)
    if params is None:
        w=np.linalg.lstsq(h,x,rcond=1.e-7)[0]
        s=np.maximum((x-h@w).std(0),.04)
        params=[w.tolist(),s.tolist()]
    w,s=map(np.asarray,params)
    return np.clip((x-h@w)/s,-3.,3.),params


def match(y,m,g,j):
    # Local conditional likelihood: each positive has unit mass, irrespective of reuse of negatives.
    h=m[:,j]; a=np.flatnonzero(y[:,j] & (abs(h)<2.25)); b=np.flatnonzero(~y[:,j])
    i,k=np.nonzero((abs(h[a,None]-h[b])<.4)&(g[a,None]!=g[b]))
    a,b=a[i],b[k]
    mass=np.exp(-.5*(h[a]/1.2)**2)/np.bincount(a,minlength=len(h))[a]
    return a,b,mass


def fit(x,m,y,g,mode):
    d=observe(x,m); rng=np.random.default_rng(73321); model=[]
    for family in FAMILIES:
        pp={}; terms=[]
        for j in family:
            z,pp[str(j)]=project(d,j,mode)
            a,b,mass=match(y,d['margin'],g,j)
            if mode=='shuffled':
                # Break the pairing within each parent-score stratum, not the base prediction.
                strata=np.floor(d['margin'][:,j]*2)
                for s in np.unique(strata):
                    k=np.flatnonzero(strata==s); z[k]=z[rng.permutation(k)]
            terms.append((z[a]-z[b],d['margin'][a,j]-d['margin'][b,j],mass))
        X,off,w=[np.concatenate(c) for c in zip(*terms)]
        beta=np.zeros(X.shape[1]); penalty=60.+.05*w.sum()
        for _ in range(9):
            p=layer.sigmoid(off+X@beta)
            grad=X.T@(w*(p-1))+penalty*beta
            hess=(X.T*(w*p*(1-p)))@X+penalty*np.eye(len(beta))
            beta-=np.linalg.solve(hess,grad)
            if np.linalg.norm(grad)<1.e-6: break
        model.append(dict(params=pp,beta=beta.tolist(),pairs=len(X),mass=float(w.sum())))
    return dict(groups=model,mode=mode,tau=m['tau'],fit='cal',data=H['cal'])


def infer(x,m,model,intervention='normal'):
    audit.require(model['tau']==m['tau'] and model['data']==H['cal'],'Readout protocol changed')
    d=observe(x,m); out=d['q'].copy()
    mode='opposite' if intervention=='opposite' else model['mode']
    for rec in model['groups']:
        for key,pp in rec['params'].items():
            j=int(key)
            if intervention=='off' or (intervention=='turns' and j not in (2,3)): continue
            z,_=project(d,j,mode,pp)
            out[:,j]+=.6*np.tanh((z@np.asarray(rec['beta']))/.6)
    return out


def table(rows, d, y, g, tau, reps):
    base=rows['baseline']; bits=layer.sigmoid(base)>=tau
    a,b=pairs(y[:,2:4],d['margin'][:,2:4],g)
    m=d['margin'][:,2:4].ravel(); keep=(abs(m[a])<1)&(abs(m[b])<1);a,b=a[keep],b[keep]
    def rate(v):
        h=v[:,2:4].ravel();return float(.5+.5*np.sign(h[a]-h[b]).mean())
    scores={}; votes=[]
    for k,z in rows.items():
        p=layer.sigmoid(z);v=p>=tau;votes.append(v)
        audit.require(z.shape==base.shape and np.isfinite(z).all(),'Invalid endpoint')
        r=audit.evaluate(y,v,p,bits);scores[k]=r
        r.update(near_n=len(a),near_images=len(np.unique(np.r_[a,b]//2)),near_rank=rate(z),
                 near_change=rate(z-base),mean_delta=(z-base).mean(0).tolist(),
                 new_fp=(~y&~bits&v).sum(0).tolist(),new_fn=(y&bits&~v).sum(0).tolist())
        print(k,np.round(r['f1'],7),r['equal_tp'],r['corrected'],r['harmed'],round(r['near_rank'],5),flush=True)
    if reps:
        for k,ci in zip(list(rows)[1:],audit.bootstrap(y,votes,g,reps)): scores[k]['delta_ci']=ci
    return scores


def run(data,root,dev=False):
    x,m,y,g,names=load(data,'cal')
    models={k:fit(x,m,y,g,k) for k in ('joint','logic','views','shuffled')}
    split='development' if dev else 'outer'
    v,mv,yv,gv,nv=load(data,split)
    audit.require(not set(names)&set(nv) and (dev or not set(g)&set(gv)), 'Contaminated evaluation')
    obs=observe(v,mv); row={'baseline':obs['q']}
    for k,model in models.items(): row[k]=infer(v,mv,model)
    for k in ('opposite','turns','off'): row[k]=infer(v,mv,models['joint'],k)
    np.testing.assert_array_equal(row['off'],row['baseline'])
    np.testing.assert_allclose(infer({k:t[:1] for k,t in v.items()},mv,models['joint']),row['joint'][:1],atol=1.e-12,rtol=0.)
    scores=table(row,obs,yv,gv,np.asarray(mv['tau']),2000)
    ref=json.loads((data/('ci29_single_full01' if dev else 'ci29_single_pilot02')/'scores_v2.json').read_bytes())
    np.testing.assert_allclose(scores['baseline']['f1'],ref['results']['signed']['f1'],atol=1.e-13,rtol=0.)
    root.mkdir(parents=True,exist_ok=True)
    audit.save(root/'weights.json',models)
    audit.save(root/'report.json',dict(mode=split,n=len(yv),fit_n=len(y),primary='joint',groups=len(set(gv)),
               group_overlap=len(set(gv)&set(g)),script=audit.sha(Path(__file__)),parent=mv['parent'],
               source=H[split],weights=audit.sha(root/'weights.json'),scores=scores,independent_test=False))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--dev',action='store_true');run(**vars(ap.parse_args()))
