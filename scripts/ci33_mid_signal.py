"""Prefix-held-out innovations relative to all 25 old scores, not an ensemble or a test result."""
import argparse
from pathlib import Path
import numpy as np
from ci33_mid_verify import predictions, archive, ap, views, ARMS, SETS
from ci33_full_verify import check, read, audit, dec, axis, digest, count, score
from ci33_reflection import ledger
from ci33_mid_gate import correlation


PLAN=dict(seed=13051,folds=5,projection_ridge=24.,rms=.25,min_n=1,reference='all 25 pilot logits',
          primary='admitted',explanation='same channel only',action='all admitted channels',uses_development=False)


def exact_actions(y,p):
    codes=y[:,:4]@(1<<np.arange(4));out=[]
    for j in range(21):
        t=y[:,4+j];a=np.zeros(5);n=0
        for code in np.unique(codes):
            mask=codes==code;pos=int(t[mask].sum())
            if not 0<pos<mask.sum():continue
            a+=pos*np.array([ap(t[mask],v) for v in p[mask,:,j].T]);n+=pos
        out.append(dict(reason=j,evaluable_positives=n,by_arm=(a/max(n,1)).tolist()))
    return out


def residual(z,features,tr):
    v=(z-z[tr].mean(0))/np.maximum(.05,z[tr].std(0))
    h=np.c_[np.ones(len(z)),v];ridge=np.eye(h.shape[1])*PLAN['projection_ridge'];ridge[0,0]=0
    return features-h@np.linalg.solve(h[tr].T@h[tr]+ridge,h[tr].T@features[tr])


def slope(d,z,y,tr):
    if not d.shape[1]:return np.zeros(len(y))
    # Offset logistic regression. No additional bias, no learned temperature or threshold.
    d=(d/np.maximum(d[tr].std(0),.05)).clip(-4.,4.);d-=d[tr].mean(0)
    x=d[tr];b=np.zeros(x.shape[1]);reg=np.eye(len(b))*len(b)/PLAN['rms']**2
    for _ in range(24):
        p=dec.sigmoid(z[tr]+x@b)
        step=np.linalg.solve((x.T*(p*(1.-p)))@x+reg,x.T@(p-y[tr])+reg@b);b-=step
        if np.linalg.norm(step)<1.e-9:break
    check(np.linalg.norm(step)<1.e-6 and np.isfinite(b).all(),'Logistic step failed')
    return d@b


def read_pilot(data,part):
    p,_,y,g,names,meta=part;root=data/'ci29_ci33fine01';tau=np.asarray(meta['tau'])
    _,_,extra,_=archive(root,y,names,tau);s=read(root/'joint_replay.json')['spec']
    a,b,z,q=views(extra['paired_native'],extra['paired_flip'],s);cut=dec.logit(tau)
    np.testing.assert_allclose(axis.read(q,q[:,dec.PI],s),z,rtol=0,atol=1.e-12)
    check(count(y,z>=cut)==read(root/'joint_replay.json')['f1'],'Pilot drift')
    return z,q,s,(a>=cut)!=(b>=cut)


def select(gate):
    spatial=gate['spatial'] if gate['spatial_screen'] else []
    ids=sorted(spatial+gate['image']);cols=np.asarray(ids,int)
    check(len(ids)==len(set(ids)) and all(gate['rows'][i]['reliability']>0 for i in ids),'Invalid admission')
    arms=np.array([gate['rows'][i]['source'] for i in ids],int)
    return cols,arms


def transfer(z,q,spec,p,y,g,gate):
    keys,ix=np.unique(g,return_inverse=True);fold=np.random.RandomState(PLAN['seed']).permutation(len(keys))[ix.reshape(-1)]%5
    k,src=select(gate);owner=np.asarray([next(t[0] for t in SETS if j in t) for j in range(4,25)])
    x=dec.logit(np.clip(p,1.e-6,1.-1.e-6));ix=np.arange(21)
    src_all=np.array([r['source'] for r in gate['rows']]);selected=x[:,src_all,ix]
    arms={'admitted':selected,'conditional_sham':x[:,1],'permuted':x[:,2],
          'global':x[:,3],'all_peak':x[:,0],'contrast':x[:,4]}
    change={name:np.zeros_like(z) for name in arms};errors=np.empty_like(z);innov=np.empty_like(selected);stats=[]
    for i in range(5):
        va=fold==i;tr=~va;check(not set(g[tr])&set(g[va]),'Prefix leakage')
        errors[va]=residual(z,y.astype(float),tr)[va];stats.append(dict(n=int(va.sum()),prefixes=len(set(g[va]))))
        for name,h in arms.items():
            d=residual(z,h,tr);use=ix if name in ('all_peak','contrast') else k
            if name=='admitted':innov[va]=d[va]
            for j in range(4):change[name][va,j]=slope(d[:,use],z[:,j],y[:,j],tr)[va]
            for r in use:change[name][va,r+4]=slope(d[:,[r]],z[:,r+4],y[:,r+4],tr)[va]
    partial=dict(action=correlation(errors[:,owner],innov).tolist(),reason=correlation(errors[:,4:],innov).tolist())
    outputs={}
    for name,d in change.items():
        updated=q+d;outputs[name]=axis.read(updated,updated[:,dec.PI],spec)
    return outputs,partial,stats


def run(data,root):
    m,parts=predictions(data,root);part=parts['outer'];p,_,y,g,names,meta=part
    gate=read(root/'gate.json');check(gate['source']==audit.sha(root/'cal.npz') and gate['identity']==m['identity'],'Gate provenance')
    z,q,spec,dis=read_pilot(data,part);tau=np.array(meta['tau']);cut=dec.logit(tau);chosen,_=select(gate)
    outputs,partial,folds=transfer(z,q,spec,p,y,g,gate);table=score(z,outputs,y,g,tau,4000)
    cond=exact_actions(y,p);within=np.array([r['by_arm'] for r in cond]);mask=np.array([r['evaluable_positives']>0 for r in cond])
    exact=dict(eligible=int(mask.sum()),mean=dict(zip(ARMS,within[mask].mean(0).tolist())),per_channel=cond)
    print('SAME_FOUR_ACTIONS',exact['mean'],'ALLOWED',chosen.tolist(),flush=True)
    for name,v in outputs.items():
        r=table['scores'][name];r['strata']=ledger(v,z,y,cut,dis)
        loss=np.logaddexp(0.,np.where(y,-v,v))-np.logaddexp(0.,np.where(y,-z,z))
        r['bce_change']=[float(loss[:,:4].mean()),float(loss[:,4:].mean())]
        print(name,r['f1'][::2],r['equal_tp'],r['corrected'],r['harmed'],r['bce_change'],flush=True)
    report=dict(plan=PLAN,source=audit.sha(root/'COMPLETE.json'),gate=audit.sha(root/'gate.json'),code=audit.sha(Path(__file__)),
                identity=m['identity'],n=len(y),order=digest(names.tolist()),folds=folds,exact_actions=exact,selected=chosen.tolist(),
                partial=partial,diagnostic=table,note='Cross-fitted direction diagnostic on pilot outputs. No test, no new RGB deployment score.')
    audit.save(root/'conditional_signal.json',report)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--data',type=Path,required=True);parser.add_argument('--root',type=Path,required=True)
    run(**vars(parser.parse_args()))
