"""Independent SVCC preflight replay and label-identity tests conditioning on action and count."""
import argparse
import json
from pathlib import Path
import numpy as np
from ci33_lift_verify import archive, axis, check, dec, digest, read, score, audit, test_delta
from ci33_jec_verify import explain, ap, OWNER


ID='048d2d49848ba0daa71710ff0226449da4d7240de4d83c02910bd284131d76c8'
ARMS=['live','role','gate','both','zero_role','zero_both']
PROBES=['bias','mismatch','scene']


def ap_samples(labels,scores,weight):
    ix=np.argsort(-scores,kind='stable')
    ends=np.r_[np.flatnonzero(np.diff(scores[ix])),len(ix)-1]
    # Each tie is one decision boundary, also under replicated prefix weights.
    w=weight[:,ix]
    seen=w.cumsum(1)[:,ends]
    hits=(w*labels[ix]).cumsum(1)[:,ends]
    steps=np.diff(hits,axis=1,prepend=0)
    return (steps*hits/np.maximum(1,seen)).sum(1)/np.maximum(1,hits[:,-1])


def buckets(y):
    groups=[]
    for i,j in enumerate(OWNER):
        m=np.asarray(OWNER)==j
        key=y[:,j].astype(int)*10+y[:,4:][:,m].sum(1)
        for code in np.unique(key):
            indices=np.flatnonzero(key==code)
            pos=int(y[indices,4+i].sum())
            if min(pos,len(indices)-pos)>=5:
                groups.append((i,int(code),indices,pos))
    return groups


def evaluate(y,g,p,reps=2000):
    parts=buckets(y)
    denom=np.bincount([i for i,_,_,_ in parts],weights=[pos for _,_,_,pos in parts],minlength=21)
    used=np.flatnonzero(denom)
    check(len(used)>0,'No supported strata')
    inverse=np.unique(g,return_inverse=True)[1].reshape(-1)
    n=int(inverse.max()+1)
    rand=np.random.default_rng(333305)
    draws=[]
    for start in range(0,1+reps,64):
        w=rand.multinomial(n,np.full(n,1/n),size=min(64,1+reps-start))
        if start==0:w[0]=1
        batch=np.zeros((len(w),len(p),21))
        for i,code,ix,pos in parts:
            sub=w[:,inverse[ix]]
            for j,arr in enumerate(p.values()):
                batch[:,j,i]+=ap_samples(y[ix,i+4],arr[ix,i],sub)*(pos/denom[i])
        draws.append(batch)
    draws=np.concatenate(draws)
    vals=draws[:,:,used].mean(-1)
    results={}
    for j,(k,s) in enumerate(p.items()):
        ap21=np.array([ap(y[:,i+4],s[:,i]) for i in range(21)])
        delta=vals[:,0]-vals[:,j]
        results[k]=dict(ap=ap21.tolist(),mean=float(ap21.mean()),by_label={str(i):float(draws[0,j,i]) for i in used},
                        conditional=float(vals[0,j]),gap=float(delta[0]),ci=np.quantile(delta[1:],[.025,.975]).tolist())
    return dict(scores=results,used=used.tolist(),pos_per_label=denom.astype(int).tolist(),
                buckets=[[int(i),code,len(ix),pos] for i,code,ix,pos in parts],prefixes=n,reps=reps,
                interpretation='Same owner action and same positive reason count. Require >=5 positives and negatives. '
                               'Within-label weights fixed by positive support; mean over eligible labels. '
                               'Paired prefix resampling; absent positive in resample gives both probes AP=0.')


def verify(data,root):
    meta,end=[read(root/name) for name in ('manifest.json','COMPLETE.json')]
    old=archive(data,data/'ci33_lift01','outer')
    check(meta['identity']==end['identity']==ID==digest({k:v for k,v in meta.items() if k!='identity'}) and
          meta['plan']['arms']==ARMS and meta['plan']['probes']==PROBES and meta['parent']==old['source'] and
          meta['split']==read(data/'ci33_local_rgb.json')['split'] and
          all(audit.sha(Path(__file__).with_name(k))==v for k,v in meta['code'].items()),'Identity')
    check(end['fit']==11646 and end['n']==3124 and end['sha']==audit.sha(root/'outputs.npz') and
          not list(root.glob('*.part')),'Completion')
    events=[json.loads(t) for t in (root/'events.jsonl').read_bytes().splitlines()]
    check(events[0]['identity']==events[-1]['identity']==ID and events[-1]['event']=='complete' and
          all([v['n'] for v in events if v['event']==k]==[5,*range(500,n,500),n]
              for k,n in [('fit',11646),('outer',3124)]),'Coverage')
    y,g,tau,spec=[old[k] for k in ('y','group','tau','spec')]
    cut=dec.logit(tau)
    cond,addr,z,p={},{},{},{}
    with np.load(root/'outputs.npz',allow_pickle=False) as d:
        np.testing.assert_array_equal(d['names'],old['names'])
        np.testing.assert_array_equal(d['live'],old['views']['live'])
        check(d['mean'].shape==(2,25) and (abs(d['mean'])<=1).all(),'Reference')
        for k in ARMS:
            v=d['live'].astype(float)
            if k!='live':
                v[:,:,:4]=d[k]
                a=d[k+'_changed']
                check(a.dtype==np.uint8 and a.shape==(3124,2,4) and a.max()<=96,'Addresses')
                addr[k]=(.75*a[:,0]+.25*a[:,1,dec.PI[:4]]).mean(0).tolist()
            z[k]=axis.read(v[:,0],v[:,1],spec)
            cond[k]=explain(v,y,z[k],cut)
            check(all(cond[k][f]==cond['live'][f] for f in ('support','restriction')),'Local reason drift')
        for k in PROBES:
            a=d['probe_'+k]
            check(a.shape==(3124,2,21) and np.isfinite(a).all(),'Diagnostic shape')
            p[k]=.75*a[:,0]+.25*a[:,1,dec.SIDE]
    np.testing.assert_array_equal(z['live'],old['live'])
    summary=score(z['live'],z,y,g,tau,4000)
    q=z['live']>=cut
    matched={k:test_delta(y,z[k],q,z['live'],g) for k in ARMS[1:]}
    row=summary['scores']['role']
    rate=float((z['role'][:,:4]>=cut[:4]).mean()-q[:,:4].mean())
    candidate=bool(all(row['f1'][j]>=summary['baseline']['f1'][j] for j in [0,2]) and
                   row['equal_tp'][0]>=5 and row['equal_tp'][1]>=0 and abs(rate)<=.0015 and matched['role']['p']<.05)
    print('role eligible',candidate,'rate',rate)
    for k,r in summary['scores'].items():print(k,r['f1'][::2],r['equal_tp'])
    visual=evaluate(y,g,p)
    passed=all(visual['scores'][k]['ci'][0]>0 for k in PROBES[1:])
    for k,r in visual['scores'].items():print(k,r['mean'],r['conditional'],r['gap'],r['ci'])
    summary.update(identity=ID,receipt=audit.sha(root/'COMPLETE.json'),verifier=audit.sha(Path(__file__)),n=len(y),
                   role_gate=candidate,rate=rate,visual_gate=passed,diagnostic=visual,contrasts=matched,addresses=addr,
                   conditional=cond,scope='Training side only. No change to parent. Probe ratings are not model output. '
                                        'Local reasons are preserved but final reasons can change through action messages.')
    return summary


if __name__=='__main__':
    apg=argparse.ArgumentParser()
    apg.add_argument('--data',type=Path,required=True)
    apg.add_argument('--root',type=Path,required=True)
    args=apg.parse_args()
    audit.save(args.root/'verified.json',verify(args.data,args.root))
