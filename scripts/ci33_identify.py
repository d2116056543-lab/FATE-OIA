"""Discriminate matched pairs with the frozen parent's evidence; test effect attribution."""
import argparse
import json
from pathlib import Path
import numpy as np
import ci33_conditional as cond
import ci30_audit as audit
import ci30_predicate as layer


def restrict(x):
    return x[:,19:25].reshape(-1,2,3)


def groupings(y,margin,g):
    a,b=cond.pairs(y[:,2:4],margin,g)
    m=margin.ravel(); keep=(abs(m[a])<1)&(abs(m[b])<1);a,b=a[keep],b[keep]
    adverse=restrict(y).any(-1); named=y[:,13:19].reshape(-1,2,3).any(-1)
    forward=y[:,0]&~y[:,1]
    s2=(adverse&~named).ravel()[b]
    masks={'all':np.ones_like(a,dtype=bool),'limit':s2,'other':~s2,'limit_forward':s2&forward[b//2],
           'limit_both_forward':s2&forward[b//2]&forward[a//2], 'fp_limit':s2&(m[b]>=0)}
    return a,b,masks


def rank_features(x,meta):
    o=cond.observe(x,meta);p=o['p'];r=restrict(p);s=np.s_[:,2:4]
    tau=restrict(np.asarray(meta['tau'])[None,:]); under=np.where(r<tau,r,0.)
    orig=restrict(layer.sigmoid(x['z']));flipped=restrict(layer.sigmoid(x['flip'][:,layer.PI]))
    prior=layer.signed_readout(x['glob'],x['flip_glob'],meta['edges'],meta['prior'],mode='mirror_only')
    # The parent's action logit already includes a global reason message. This is not pure vision.
    pre=.75*x['z'][s]+.25*x['flip'][:,[3,2]]
    phi={'flip':-o['gap'][s], 'sub':-under.max(-1), 'lim_max':-r.max(-1),'lim_sum':-r.sum(-1),
         'disagree':abs(orig-flipped).max(-1), 'long':np.tile((p[:,0]-p[:,1])[:,None],2),
         'global_gap':-o['loc'][s], 'lim_gap':(r-restrict(layer.sigmoid(prior))).max(-1),
         'pre_minus_msg':2*pre-o['q'][s], 'address':o['contrast'][s], 'cross':o['swap'][s],
         'veh':-r[:,:,0], 'lane':-r[:,:,1], 'line':-r[:,:,2]}
    return o,phi


def witness(root,tag,d,names,phi):
    end=json.loads((root/'COMPLETE.json').read_bytes());cfg=json.loads((root/'manifest.json').read_bytes())
    path=root/(tag+'.npz')
    audit.require(end['exact'] and cfg['identity']==end['identity'] and cfg['parent']==audit.PILOT and
                  cfg['arms']==['geometry','predicate','shift40','context'] and cfg['area']==216 and
                  not cfg['feature_cache'] and not cfg['uses_test'] and end['files'][path.name]==audit.sha(path), 'Protocol')
    ix=np.flatnonzero((abs(d['margin'][:,2:4])<=1.25).any(1))
    with np.load(path,allow_pickle=False) as f:
        audit.require(np.array_equal(f['idx'],ix) and np.array_equal(f['names'],names[ix]) and
                      str(f['identity'])==end['identity'] and f['z'].shape==(len(ix),2,4,25),'Mask rows')
        np.testing.assert_allclose(f['base'],d['q'][ix],rtol=0.,atol=1.e-12)
        z=f['z'];overlap=f['overlap']
    for j,k in enumerate(cfg['arms']+['opposite']):
        side=np.array([0,1]); labels=np.array([2,3]); use=j if j<4 else 1
        value=z[:,side if j<4 else 1-side,use,:]
        a=value[:,side,labels]
        r=layer.sigmoid(value[:,side[:,None],np.arange(19,25).reshape(2,3)])
        for suffix,term in [('action',d['q'][ix,2:4]-a),('lim',(restrict(layer.sigmoid(d['q'][ix]))-r).sum(2))]:
            field=np.zeros((len(names),2));field[ix]=term;phi[k+'_'+suffix]=field
    return dict(n=len(ix),intersection_fraction=overlap.mean((0,1)).tolist())


def design(phi,key):
    groups={'I1':['flip','sub','lim_sum','disagree','long'],
            'I2':['global_gap','lim_gap','pre_minus_msg'], 'address':['address','cross'],
            'typed':['veh','lane','line'], 'I3':['geometry_action','geometry_lim','context_action','context_lim'],
            'I4':['predicate_action','predicate_lim','context_action','context_lim'],
            'shift':['shift40_action','shift40_lim','context_action','context_lim'],
            'opposite':['opposite_action','opposite_lim','context_action','context_lim']}
    return np.stack([phi[k] for k in groups[key]],2)


def calibrate(x,y,g,margin,apply,apply_m):
    def basis(h): return np.stack([np.ones_like(h),h],1)
    terms=[];correct=[];a_scale=[]
    for j in range(2):
        valid=abs(margin[:,j])<1.25;h=margin[valid,j];z=x[valid,j]
        slope=np.linalg.lstsq(basis(h),z,rcond=1.e-7)[0];z=z-basis(h)@slope
        scale=z.std(0).clip(.01);a_scale.append([slope.tolist(),scale.tolist()])
        app=(apply[:,j]-basis(apply_m[:,j])@slope)/scale
        correct.append(np.where((abs(apply_m[:,j])<1.25)[:,None],app.clip(-3.,3.),0.))
        z=(z/scale).clip(-3.,3.);v=y[valid,j];group=g[valid]
        a,b=np.nonzero(v[:,None]&~v[None,:]&(abs(h[:,None]-h[None,:])<.4)&(group[:,None]!=group[None,:]))
        mass=1./np.bincount(a,minlength=len(h))[a]
        terms.append((z[a]-z[b],h[a]-h[b],mass))
    X,offset,w=[np.concatenate(i) for i in zip(*terms)];beta=np.zeros(X.shape[1])
    for _ in range(8):
        p=layer.sigmoid(offset+X@beta)
        hess=(X.T*(w*p*(1.-p)))@X+np.eye(len(beta))*60.
        beta-=np.linalg.solve(hess,X.T@(w*(p-1.))+60.*beta)
    return .5*np.tanh((np.stack(correct,1)@beta)/.5),dict(w=beta.tolist(),norm=a_scale,pairs=len(w))


def rates(m,fields,y,g):
    a,b,masks=groupings(y,m,g)
    out={}
    for cat,mask in masks.items():
        i,k=a[mask],b[mask]
        def rank(v):return float(.5+.5*np.sign(v.ravel()[i]-v.ravel()[k]).mean())
        r=dict(pairs=len(i),unique_images=len(np.unique(np.r_[i,k]//2)),parent=rank(m),features={})
        for key,v in fields.items():
            r['features'][key]=dict(alone=rank(v),combined=rank(m+v))
        out[cat]=r
    return out


def interval(m,y,g,fields,reps=4000):
    # Resample both endpoints together by prefix. Repeated images do not become independent pairs.
    a,b,_=groupings(y,m,g);ix=np.unique(g,return_inverse=True)[1].ravel();n=ix.max()+1
    rng=np.random.default_rng(232713);records=[]
    def wins(x):return .5+.5*np.sign(x.ravel()[a]-x.ravel()[b])
    base=wins(m);features=np.column_stack([x for v in fields.values() for x in [wins(v),wins(m+v)-base]])
    for _ in range(reps//100):
        w=rng.multinomial(n,np.ones(n)/n,size=100)
        weight=w[:,ix[a//2]]*w[:,ix[b//2]]
        records.append(weight@features/weight.sum(1,keepdims=True))
    bounds=np.percentile(np.concatenate(records),[2.5,97.5],axis=0).T.reshape(len(fields),2,2)
    return {k:dict(alone=z[0].tolist(),delta=z[1].tolist()) for k,z in zip(fields,bounds)}


def diagnose(y,g,o,phi):
    adverse=restrict(y).any(-1); f=y[:,0]&~y[:,1];same=y[:,2:4]
    report=dict(forward_limit=(adverse&f[:,None]).sum(0).tolist(),positive_with_limit=(same&adverse&f[:,None]).sum(0).tolist(),
                pairs=rates(o['margin'][:,2:4],phi,y,g))
    a,b=cond.pairs(y[:,:2],o['margin'][:,:2],g);m=o['margin'][:,1]
    a,b=a[a%2==1]//2,b[a%2==1]//2
    ok=(abs(m[a])<1)&(abs(m[b])<1)&y[a,7:11].any(1)&~y[a,11:13].any(1)&f[b]
    i,k=a[ok],b[ok]
    if len(i):
        def win(v):return float(.5+.5*np.sign(v[i]-v[k]).mean())
        report['obstacle_stop']=dict(pairs=len(i),images=len(np.unique(np.r_[i,k])),parent=win(m),
                obstacle=win(o['p'][:,7:11].max(1)),local=win(o['loc'][:,1]),address=win(o['contrast'][:,1]))
    return report


def run(data,root,masks):
    x,m,y,g,n=cond.load(data,'cal');v,mv,t,h,nv=cond.load(data,'outer')
    old,u=rank_features(x,m);obs,f=rank_features(v,mv)
    audit.require(not set(g)&set(h) and np.array_equal(m['tau'],mv['tau']),'Overlap or threshold drift')
    keys=['I1','I2','typed','address'];details={}
    if masks:
        details=dict(cal=witness(masks,'cal',old,n,u),outer=witness(masks,'outer',obs,nv,f))
        keys+=['I3','I4','shift','opposite']
    ma,mb=old['margin'][:,2:4],obs['margin'][:,2:4]
    models={};effects={};rows={'baseline':obs['q']}
    for k in keys:
        effect,models[k]=calibrate(design(u,k),y[:,2:4],g,ma,design(f,k),mb)
        effects[k]=effect;rows[k]=obs['q'].copy();rows[k][:,2:4]+=effect
    report=diagnose(t,h,obs,{**f,**effects});report['ci']=interval(mb,t,h,effects)
    report['scores']=cond.table(rows,obs,t,h,np.array(m['tau']),2000)
    for k in keys:
        print(k,[report['pairs'][s]['features'][k] for s in ('all','limit','other')],report['ci'][k],flush=True)
    root.mkdir(exist_ok=True,parents=True)
    audit.save(root/'identified.json',dict(script=audit.sha(Path(__file__)),models=models,mask=details,**report))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--masks',type=Path);run(**vars(ap.parse_args()))
