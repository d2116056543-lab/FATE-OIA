"""Five prefix-excluded residual audits. Folds isolate the new readout, not the old pilot."""
from pathlib import Path
import argparse
import numpy as np
import ci33_proto_rgb as rgb
from ci33_claim_screen import check, read, audit, atomic, object_sha256, PI, sigmoid, folds, pair_ap, residual
from ci33_pivot_verify import b, marginal, STATES, decode, offset
from ci33_protobank import PLAN, SIDE, OWNER
from ci33_claim import GROUPS


ARMS=PLAN['arm']
RIDGE=.01


def load(data,root):
    t,y,g,sha=rgb.old.load(data,data/'ci33_claim01','fit');s=read(root/'manifest.json');d=read(root/'COMPLETE.json')
    check(d['identity']==s['identity']==object_sha256({k:v for k,v in s.items() if k!='identity'}) and
          s['source']==sha and not s['test'] and not s['cache'] and s['code']==audit.sha(Path(rgb.__file__)) and
          s['paths']==rgb.paths.ARMS and s['intervention']==audit.sha(Path(rgb.paths.__file__)) and
          s['plan']==PLAN and d['manifest']==audit.sha(root/'manifest.json') and d['sha']==audit.sha(root/'scores.npz') and
          len(y)==d['n']==11646 and not list(root.glob('*.part')) and len(d['blocks'])==20,'Incomplete pilot')
    check(rgb.verify_bank(data,data/'ci33_orbit02')[1]==s['bank'],'Bank drift')
    with np.load(root/'scores.npz',allow_pickle=False) as f:
        names=f['names'];u={k:f[k] for k in f.files if k!='names'}
    rgb.validate(u,len(y));check(object_sha256(names.tolist())==s['order'],'Order')
    np.testing.assert_array_equal(t['views'],u['views'])
    for i,digest in enumerate(d['blocks']):
        j=i*600;path=root/f'probe_{j:05d}.npz';check(audit.sha(path)==digest,'Component hash')
        with np.load(path,allow_pickle=False) as f:
            for k in u:np.testing.assert_array_equal(u[k][j:j+600],f[k])
    return t,u,y,g,d['sha']


def make(t,k,arm):
    i=ARMS.index(arm) if arm in ARMS[:5] else 0
    x=t['psi'][:,k,i].astype(float);a=t['alpha'][:,k].astype(float)
    if arm=='wrong_regime':a=a[:,[1,0,3,2]]
    if arm=='unconditional':a=np.full_like(a,.25)
    return x,a


def ridge(x,a,z,y,valid):
    """Forwards and stops have independent heads. Lateral maps use mirrored features."""
    train=~valid;out=np.zeros((valid.sum(),25));params=[]
    def fit(x,tr,score,truth):
        # Center products, not just their factors, to avoid an implicit location offset.
        u=x[tr];mean=u.mean(0);std=u.std(0).clip(1e-8);u=(u-mean)/std
        p=sigmoid(score[tr]);h=u.T@((p*(1-p))[:,None]*u)
        w=np.linalg.solve(h+len(u)*RIDGE*np.eye(u.shape[1]),u.T@(truth[tr]-p))
        change=(x[~tr]-mean)/std@w;params.append(dict(mean=mean.tolist(),sd=std.tolist(),coef=w.tolist()))
        return .5*np.tanh(change/.5)
    # The sum of the four regime weights is one. Do not add a redundant fifth predictor.
    mean=x[train].mean(0);mean=.5*(mean+mean[SIDE]);v=x-mean
    for j in range(25):
        r=PI[j]
        if r<j:continue
        cols=[j] if j==r else [j,r];features=[]
        for c in cols:
            if c<4:
                source=v[:,SIDE] if c==3 else v
                design=(a[:,c,:,None]*source[:,None,:]).reshape(len(z),-1)
            else:design=a[:,OWNER[c-4]]*v[:,c-4,None]
            features.append(design)
        w=fit(np.vstack(features),np.tile(train,len(cols)),z[:,cols].T.ravel(),y[:,cols].T.ravel())
        out[:,cols]=w.reshape(len(cols),-1).T
    check(len(params)==18 and sum(len(q['coef']) for q in params)==312,'Unexpected fitted dimensions')
    return out,dict(centers=mean.tolist(),parameters=params)


def conserve(before,delta,weights):
    p=np.logaddexp(0.,before);q=np.logaddexp(0.,before+delta);result=q.copy();worst=0.
    for l,h in GROUPS:
        j=slice(l,h);base=(p[:,j]*weights[j]).sum(1);after=(q[:,j]*weights[j]).sum(1)
        result[:,j]*=(base/after)[:,None]
        worst=max(worst,float(abs((result[:,j]*weights[j]).sum(1)-base).max()))
    check(worst<1e-12,'Allocation drift')
    return result+np.log(-np.expm1(-result)),worst


def replay(t,delta,dx,spec):
    # One scene-conditioned tilt, broadcast once to both views in aligned coordinates.
    v=t['views'].astype(float);e=t['energy'].astype(float);u=v.copy()
    tilt=np.stack((delta[:,:4],delta[:,PI[:4]]),axis=1)@STATES.T
    u[:,:,:4]+=marginal(e+tilt)-marginal(e)
    z=decode(u,spec,dx);edges=np.asarray(spec['edges']);w=abs(edges).sum(0)
    pre=b.dec.signed_readout(v[:,0],v[:,1],edges,spec['prior'],mode='mirror_only')[:,13:]+offset(v,spec,dx)
    # Longitudinal allocation comes after the joint projection, lateral allocation
    # before the reciprocal action-to-reason message, matching the parent contract.
    origin=np.column_stack((z[:,4:13],pre));p,err=conserve(origin,delta[:,4:],w)
    z[:,4:]+=p-origin
    return z,err


def stats(score,z,y,cut,pairs):
    result={};d=score-z;quota=z>=cut;bits=score>=cut;fixed=b.fixed_volume(score,quota)
    for name,ix in [('act',range(4)),('exp',range(4,25))]:
        q=[pair_ap(y[:,i],score[:,i],pairs) for i in ix];x=d[:,ix];hit=bits[:,ix]==y[:,ix];old=quota[:,ix]==y[:,ix]
        result[name]=dict(mean=np.mean(q,0).tolist(),per_label=q,share=float((x.mean(0)**2).sum()/max(1e-28,np.mean(x*x,0).sum())),
             same_count_tp=int((fixed[:,ix]&y[:,ix]).sum()-(quota[:,ix]&y[:,ix]).sum()),changed=int((hit!=old).sum()),
             fixed=int((hit&~old).sum()),hurt=int((~hit&old).sum()),abs=float(abs(x).mean()))
    return result


def separation(u,y):
    # Test the empirical premise: frequency is not a measurement of gate strength.
    w=u['weighted'][:,0].astype(float);v=u['norm'][:,0].astype(float);result=[]
    for j,a in enumerate(OWNER):
        cond=y[:,a] if j<15 else ~y[:,a];pos=y[:,j+4];row={}
        for k,mask in [('reported',pos),('unreported_aligned',~pos&cond),('unreported_opposed',~pos&~cond)]:
            row[k]=dict(n=int(mask.sum()),avg_gate=float((w[mask,j]/v[mask,j]).mean()) if mask.any() else None,
                        norm=float(w[mask,j].mean()) if mask.any() else None)
        result.append(row)
    return result


def intervention(u,z,y,g,cut,dx,spec,pairs):
    out={};before=z>=cut
    for i,key in enumerate(rgb.paths.ARMS):
        x=u['views'].copy();x[:,:,:4]=u['gate_actions'][:,:,i];v=decode(x,spec,dx)
        report=stats(v,z,y,cut,pairs);q=b.fixed_volume(v,before);buckets={}
        for j in (2,3):
            side=9+3*(j-2);start=4+side;reported=y[:,start:start+3].any(1)
            mask=u['gate_mass'][:,0,j-2]<.05
            for name,keep in [('reported',reported),('silent',~reported),('low',mask),('all',np.ones_like(mask))]:
                orig=before[:,j]==y[:,j];after=(v[:,j]>=cut[j])==y[:,j]
                d=(q[:,j]&y[:,j]).astype(int)-(before[:,j]&y[:,j]).astype(int)
                buckets[str(j)+'_'+name]=dict(n=int(keep.sum()),fixed=int((~orig&after&keep).sum()),hurt=int((orig&~after&keep).sum()),
                         tp=int(d[keep].sum()),logit_abs=float(abs(v[keep,j]-z[keep,j]).mean()) if keep.any() else None)
        report.update(buckets=buckets,cells=u['gate_cells'][:,:,i].mean((0,1)).tolist(),macros=b.count(y,v>=cut)[::2]);out[key]=report
    return out


def screen(data,root):
    t,u,y,g,sha=load(data,root);f,pairs=folds(g);z,mom,dx,spec=rgb.old.restore(data,t);cut=b.dec.logit(spec['tau'])
    zero,err=replay(t,np.zeros_like(z),dx,spec);np.testing.assert_allclose(z,zero,atol=2e-12,rtol=0)
    v=t['views'].astype(float);field=u['field'].astype(float)
    def mix(d):return b.dec.signed_readout(d[:,0],d[:,1],spec['edges'],spec['prior'],mode='mirror_only')
    psi=u['psi'][np.arange(len(y)),f,0].astype(float)
    rem=residual(psi[...,None],mix(v)[:,4:],np.concatenate((mom[:,4:],mix(field)[:,4:,None]),2))[:,0]
    results={'original':stats(z,z,y,cut,pairs)};pred={};fold_stats={}
    for arm in ARMS:
        delta=np.zeros_like(z);fold_stats[arm]=[]
        for k in range(5):
            x,a=make(u,k,arm);test=f==k
            delta[test],_=ridge(x,a,z,y,test)
        out,err=replay(t,delta,dx,spec);entry=stats(out,z,y,cut,pairs)
        for j,ix in [('act',slice(0,4)),('exp',slice(4,None))]:
            d=delta[:,ix];entry[j]['input_share']=float((d.mean(0)**2).sum()/max(1e-28,(d*d).mean(0).sum()))
        entry['mass_error']=err;results[arm]=entry;pred[arm]=out
        for k in range(5):
            test=f==k;fold_stats[arm].append(stats(out[test],z[test],y[test],cut,folds(g[test])[1]))
        print(arm,[(j,entry[j]['mean'],entry[j]['same_count_tp'],entry[j]['share']) for j in ('act','exp')],flush=True)
    gates={'residual':bool(np.median(rem)>=.40)}
    for j in ('act','exp'):
        main=results['primary'][j];gates[j+'_constant']=max(main['share'],main['input_share'])<.25
        for k in ('random','outside'):
            gates[j+'_'+k]=bool(np.all(np.asarray(main['mean'])>results[k][j]['mean']))
    check(not (root/'verified.json').exists(),'Do not overwrite previous evaluation')
    digest=atomic_npz(root/'crossfit.npz',folds=f,original=z,**pred)
    report=dict(gates=gates,eligible=all(gates.values()),n=len(y),prefixes=len(set(g)),score_sha=digest,source=sha,
                intervention=intervention(u,z,y,g,cut,dx,spec,pairs),
                code=audit.sha(Path(__file__)),results=results,folds=fold_stats,gate_observations=separation(u,y),
                variance=rem.tolist(),median=float(np.median(rem)),ridge=RIDGE,parameters=312,
                scope='Only the new centers and scalar probe are fold-excluded. Parent already saw fit data. Not held-out accuracy.')
    print('variance',report['median'],'gates',gates,flush=True);atomic(root/'verified.json',report)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--root',type=Path,required=True)
    screen(**vars(p.parse_args()))
