"""Verify single-head address interventions, then diagnose the predictability of their utility."""
import argparse
import json
from pathlib import Path

import numpy as np
from ci33_ground_verify import audit,axis,check,dec,digest,load,read,OWNER
from ci33_mir_cond import test_delta
from ci33_switchroom import bound
from ci33_verify import score


ID='82d1ed8ce2b76d5068ca59aee7809694ba04c5c2136d1e953f9faaa205d722bc'
ARMS=['live','static','lift','whole','shift','wrong']
PROBES=['margin','predicate','address','shuffled']


def archive(data,root,part):
    ref=data/'ci33_ground01';m=read(root/'manifest.json');done=read(root/'COMPLETE.json')
    check(m['identity']==done['identity']==ID==digest({k:v for k,v in m.items() if k!='identity'}),'Wrong run')
    check(m['parent']==audit.sha(ref/'COMPLETE.json') and m['weight']==read(ref/'manifest.json')['weight'] and
          m['spec']==read(ref/'manifest.json')['spec'] and m['backbone']==read(data/'ci29_ci33fine01/manifest.json')['frozen'], 'Parent')
    check(all(audit.sha(Path(__file__).with_name(k))==v for k,v in m['code'].items()),'Source')
    check(not list(root.glob('*.part')) and not list(root.glob('*.incoming')),'Partial file')
    log=[json.loads(x) for x in (root/'events.jsonl').read_bytes().splitlines()];n=m['plan'][part]
    check(log[0]['identity']==ID==log[-1]['identity'] and log[-1]['event']=='complete' and
          [r['n'] for r in log if r['event']==part]==[5,*range(400,n,400),n], 'Incomplete log')
    rec=done['results'][part]; path=root/(part+'.npz')
    check(n==rec['n'] and rec['exact'] and audit.sha(path)==rec['sha'],'Output digest')
    r=load(data,ref,part);views={};z={};changes={};s=m['spec']
    with np.load(ref/(part+'.npz'),allow_pickle=False) as f, np.load(path,allow_pickle=False) as d:
        np.testing.assert_array_equal(r['names'],d['names']);np.testing.assert_array_equal(f['names'],d['names'])
        old=f['views'];np.testing.assert_array_equal(d['live'],old[:,:,:4]);t=d['stats']
        check(t.shape==(n,2,4,12) and np.isfinite(t).all() and abs(t[...,:7]).max()<=1.00001,'Diagnostics')
        check(set(d.files)=={'names','stats',*ARMS,*(k+'_changed' for k in ARMS)},'Unexpected archive')
        for k in ARMS:
            a=d[k];c=d[k+'_changed'];check(a.shape==c.shape==(n,2,4) and np.isfinite(a).all() and
                  c.dtype==np.uint8 and c.max()<=96 and (c.any()==(k!='live')), 'Support')
            v=views[k]=old.copy();v[:,:,:4]=a;z[k]=axis.read(v[:,0],v[:,1],s)
            changes[k]=(.75*c[:,0]+.25*c[:,1,[0,1,3,2]]).mean(0).tolist()
        np.testing.assert_array_equal(z['live'],r['live'])
    return dict(r,views=views,z=z,address_stats=t,changed=changes,spec=s,source=rec['sha'])


def design(r,shuffle_seed):
    """One row per image/action. Do not use labels or development data for descriptors."""
    q=r['z'];v=r['views'];cut=dec.logit(r['tau'])[:4];a=q['live'][:,:4]-cut;b=q['static'][:,:4]-cut
    def align(x):return x[:,0],x[:,1][:,[0,1,3,2]]
    u,f=align(v['live'][:,:,:4]); s,t=align(v['static'][:,:,:4]);factors=align(r['address_stats'])
    keys=np.broadcast_to(np.eye(4),(len(a),4,4));ux=(a+b)/2;d=b-a
    base=np.concatenate([keys,np.stack([ux,d,abs(d),u-f,s-t,abs(s-t)-abs(u-f),r['early'][:,:4]-cut],2)],2)
    prob=r['prob']; signal=[]
    for k in range(4):
        mask=OWNER==k;sign=np.where(np.where(mask)[0]<15,1.,-1.)
        p=prob[:,mask];bulk=(p*sign).sum(1)
        signal.append(np.stack([p.max(1),p.mean(1),bulk,(p*(1.-p)).mean(1)],1))
    semantic=np.concatenate([base,np.stack(signal,1)],2)
    stats=.75*factors[0]+.25*factors[1]
    full=np.concatenate([stats,stats*d[...,None],stats*ux[...,None]],2)
    placebo=full.copy();rng=np.random.default_rng(shuffle_seed);g=np.asarray(r['group'])
    for k in range(4):
        for box in np.array_split(ux[:,k].argsort(kind='stable'),10):
            ids=box[g[box].argsort(kind='stable')];m=np.unique(g[ids],return_counts=True)[1].max()
            donor=np.roll(ids,rng.integers(m,len(ids)-m+1));check(not (g[ids]==g[donor]).any(),'Prefix collision')
            placebo[ids,k]=full[donor,k]
    return dict(margin=base,predicate=semantic,address=np.concatenate([semantic,full],2),
                shuffled=np.concatenate([semantic,placebo],2))


def estimate(cal,outer,y):
    # A fixed, pooled ridge slope. No label-dependent early stopping or hyperparameter selection.
    x=cal.reshape(-1,cal.shape[-1]); t=y.reshape(-1).astype(float)
    mu=x.mean(0); scale=np.maximum(.05,x.std(0))
    def transform(z):return np.c_[np.ones(len(z)),((z-mu)/scale).clip(-5.,5.)]
    h=transform(x); reg=np.eye(h.shape[1])*32; reg[0,0]=.001;beta=np.zeros(h.shape[1])
    for _ in range(40):
        p=dec.sigmoid(h@beta);step=np.linalg.solve((h.T*(p*(1-p)))@h+reg,h.T@(p-t)+reg@beta)
        beta-=step
        if np.linalg.norm(step)<1.e-9:break
    check(np.linalg.norm(step)<1.e-6 and np.isfinite(beta).all(),'Risk fit')
    return dec.sigmoid(transform(outer.reshape(-1,outer.shape[-1]))@beta).reshape(-1,4)


def auc(t,s):
    t=np.asarray(t,bool);a=s[t];b=s[~t]
    if not len(a) or not len(b):return None
    return float(.5+.5*np.sign(a[:,None]-b[None,:]).mean())


def diagnostic(cal,r):
    x=design(cal,28310);u=design(r,28311);y=r['y'];cut=dec.logit(r['tau']);z=r['live'];b=z>=cut
    static=r['z']['static'];other=static>=cut; flip=(b!=other)[:,:4];fix=(other==y)[:,:4];details={};policies={}
    # At fixed cuts, compare the expected F1 utility of two bits: predict positive iff p>F1/2.
    # Estimate the utility price on calibration images, not the held-out prediction volume.
    p0=cal['live'][:,:4]>=cut[:4];t=cal['y'][:,:4]; price=(p0&t).sum(0)/np.maximum(1,p0.sum(0)+t.sum(0))
    for k in PROBES:
        prob=estimate(x[k],u[k],t); sign=np.where(other[:,:4],1.,-1.);utility=sign*(prob-price)
        use=flip&(utility>0.);v=r['views']['live'].copy()
        for i,ids in enumerate([[0,1,2,3],[0,1,3,2]]):
            v[:,i,:4]=np.where(use[:,ids],r['views']['static'][:,i,:4],v[:,i,:4])
        q=policies[k]=axis.read(v[:,0],v[:,1],r['spec'])
        np.testing.assert_array_equal(q[:,:4]>=cut[:4],np.where(use,other[:,:4],b[:,:4]))
        details[k]=dict(auc=auc(fix[flip],utility[flip]),by_action=[auc(fix[:,j][flip[:,j]],utility[:,j][flip[:,j]]) for j in range(4)],
                        used=use.sum(0).tolist(),fix=(use&fix).sum(0).tolist(),harm=(use&~fix).sum(0).tolist())
    tab=score(z,policies,y,r['group'],r['tau'],4000)
    tab.update(utility=details,price=price.tolist(),disagreements=flip.sum(0).tolist(),positives=(flip&fix).sum(0).tolist(),
               paired={k:test_delta(y,policies['address'],b,policies[k],r['group']) for k in PROBES if k!='address'},
               scope='Train-side diagnostic only. Conditional on observed disagreement. Per-action marginal switches '
                     'need not be a single consistent 16-state energy. Never a deployment candidate or a threshold scan.')
    return tab


def verify(data,root):
    parts={k:archive(data,root,k) for k in ['cal','outer']};c=parts['cal'];r=parts['outer']
    check(not set(c['group'])&set(r['group']),'Prefix leak');out={}
    for part,v in parts.items():
        y,g,z,tau=v['y'],v['group'],v['z'],v['tau'];cut=dec.logit(tau);b=z['live']>=cut
        tab=out[part]=score(z['live'],z,y,g,tau,4000);tab['changed']=v['changed'];tab['sha']=v['source']
        tab['room']=bound(y[:,:4],b[:,:4],[(z['static']>=cut)[:,:4]])
        tab['contrast']={k:test_delta(y,z['lift'],b,z[k],g) for k in ARMS if k!='lift'}
        for k,s in tab['scores'].items():
            print(part,k,np.round(s['f1'][::2],7),s['equal_tp'],s['corrected'],s['harmed'],flush=True)
    main=out['outer'];s=main['scores']['lift'];ctrl=main['contrast']
    gates=dict(action=s['f1'][0]>main['baseline']['f1'][0] and s['equal_tp'][0]>=10 and s['delta_ci'][0][0]>0,
               reason=s['f1'][2]>main['baseline']['f1'][2] and s['equal_tp'][1]>=1,ordering=min(s['decomposition']['rank'])>0,
               matched=all(ctrl[k]['tp']>=5 and ctrl[k]['p']<.025 for k in ['shift','wrong']))
    out.update(identity=ID,receipt=audit.sha(root/'COMPLETE.json'),code=audit.sha(Path(__file__)),gates=gates,
               passed=all(gates.values()),diagnostic=diagnostic(c,r),independent_test=False)
    for k,s in out['diagnostic']['scores'].items():
        print('diagnostic',k,np.round(s['f1'][::2],7),s['equal_tp'],s['corrected'],s['harmed'],out['diagnostic']['utility'][k]['auc'])
    print(gates);return out


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--root',type=Path,required=True)
    args=p.parse_args();audit.save(args.root/'verified.json',verify(args.data,args.root))
