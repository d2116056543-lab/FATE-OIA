"""Does moving the query help at fixed volume, with the other three action columns held fixed?"""
import argparse
import json
from pathlib import Path
import numpy as np
from ci33_risk_verify import b,roles,tally,protocol,PARTS

ID='73d7135343b0e34b0fa8413c79368cb3128e669dac5560d4f26f6f4aa2df0b37'


def difficult(base,live,truth,cut,groups,mask=None,reference=None):
    # Define membership on the same reference for all arms in a training comparison.
    ref=base if reference is None else reference
    keep=np.abs(ref-cut)<=.5
    if mask is not None:keep &= mask
    pos=np.flatnonzero(keep&truth);neg=np.flatnonzero(keep&~truth)
    i,j=np.where((abs(ref[pos,None]-ref[None,neg])<=.1)&(groups[pos,None]!=groups[None,neg]))
    a,c=pos[i],neg[j]
    def win(v):
        diff=v[a]-v[c]
        return float(((diff>0)+.5*(diff==0)).mean()) if len(a) else None
    return dict(n=len(a),unique=len(np.unique(np.r_[a,c])),static=win(base),delta=win(live-base),live=win(live))


def contrast(base,live,y,cut,g,quota=None,ref=None):
    truth=y[:,:4];before=base>=cut;now=live>=cut;quota=now if quota is None else quota
    d=((b.fixed_volume(live,quota)&truth).astype(int)-(b.fixed_volume(base,quota)&truth).astype(int))
    change=live-base;v=roles(y);sub={};pairs=[]
    for key,mask in [('all',v>=0),('silent',v==0),('reported',v>0),('mixed',v==3)]:
        keep=mask[:,2:];sub[key]=tally(truth[:,2:],before[:,2:],now[:,2:],keep)
        sub[key]['gain']=int((d[:,2:]*keep).sum())
        sub[key]['pairs']=[difficult(base[:,j],live[:,j],truth[:,j],cut[j],g,mask[:,j],
                                     None if ref is None else ref[:,j]) for j in (2,3)]
    for j in range(4):
        pairs.append(difficult(base[:,j],live[:,j],truth[:,j],cut[j],g,reference=None if ref is None else ref[:,j]))
    sq=np.mean(change**2,0);share=np.divide(change.mean(0)**2,sq,out=np.zeros(4),where=sq>0)
    b.check(sub['silent']['gain']+sub['reported']['gain']==sub['all']['gain'],'Bucket accounting')
    return dict(benefit=d.sum(0).tolist(),lateral=b.sign_test(d[:,2:].sum(1),g),all=b.sign_test(d.sum(1),g),
                squared_mean_share=share.tolist(),fraction_positive=(change>0).mean(0).tolist(),
                errors_prevented=((before!=truth).sum(0)-(now!=truth).sum(0)).tolist(),pairs=pairs,buckets=sub)


def verify(data,root):
    risk=data/'ci29_ci33risk01';m,e,_=protocol(data,risk)
    u,c=[b.read(root/f) for f in ('manifest.json','COMPLETE.json')]
    sha=b.audit.sha(root/'pred.npz');hashes=b.read(root/'remote_hashes.json')
    b.check(c['identity']==ID==u['identity']==b.digest({k:v for k,v in u.items() if k!='identity'}) and
            u['checkpoint']==c['checkpoint']==e['checkpoint']==hashes['last.pth'] and u['parent']==e['identity'] and
            u['split']==m['split'] and u['public']==m['public'] and u['trained']==e['trained']['original'] and
            not u['uses_test'] and not u['cache'] and u['primary']=='static_single' and
            c['n']==3124 and c['cal']==1312 and 0<=c['max_error']<1.e-5 and
            all(Path(k).name==k and b.audit.sha(Path(__file__).with_name(k))==v for k,v in u['source'].items()) and
            c['files']['pred.npz']==sha==hashes['pred.npz'] and not list(root.glob('*.part')) and not list(root.glob('*.incoming')),'Protocol')
    logs=[json.loads(s) for s in (root/'events.jsonl').read_bytes().splitlines()]
    seq=[('init',None)]+[('outer',n) for n in [30,900,1800,2700,3124]]+[('cal',n) for n in [30,900,1312]]+[('complete',None)]
    b.check([(r['event'],r.get('n')) for r in logs]==seq and logs[0]['identity']==ID and logs[-1]['digest']==sha,'Journal')
    out={};cut=b.dec.logit(m['tau'])[:4];modes=['static','bare','swap']
    with np.load(root/'pred.npz',allow_pickle=False) as d,np.load(risk/'pred.npz',allow_pickle=False) as src:
        keys=['names','views','pooled']+[k+t for k in modes for t in ('','_single','_shift','_changed')]
        b.check(set(d.files)=={p+'_'+k for p in PARTS for k in keys},'Unexpected archive')
        for part in PARTS:
            _,meta,y,g,names=b.cond.load(data,part);p=part+'_';r=p+'original_';v=d[p+'views']
            for a,t in [(names,d[p+'names']),(names,src[p+'names']),(y,src[p+'y']),(m['tau'],meta['tau']),
                        (v,src[r+'views']),(d[p+'static'],src[r+'static']),(d[p+'static_changed'],src[r+'changed'])]:
                np.testing.assert_array_equal(a,t)
            def score(t):
                x=v.copy()
                if t.shape==v.shape:x=t
                else:x[:,:,:4]=t
                return b.dec.signed_readout(x[:,0],x[:,1],src['original_edges'],m['prior'])[:,:4]
            live=score(v);rows={};out[part]=rows
            for key in modes:
                z=d[p+key+'_single'];shift=d[p+key+'_shift'];chg=d[p+key+'_changed']
                b.check(z.shape==shift.shape==chg.shape==(len(y),2,4) and chg.dtype==np.uint8 and chg.max()<=96,'Shape')
                np.testing.assert_allclose(z,v[:,:,:4]+shift,atol=1.e-5,rtol=0)
                np.testing.assert_allclose(score(z)-live,b.dec.combine(shift[:,0].astype(float),shift[:,1].astype(float)),rtol=0,atol=1.e-5)
            for key in [*modes,*(k+'_single' for k in modes),'pooled','field','wrong']:
                t=src[r+key] if key in ('field','wrong') else d[p+key];base=score(t)
                rows[key]=contrast(base,live,y,cut,g)
                print(part,key,rows[key]['benefit'],rows[key]['errors_prevented'],[round(x['delta'],3) if x['n'] else None for x in rows[key]['pairs']])
            expected=b.read(risk/'geo_preflight.json')['parts'][part]['interventions']['original']
            for key in ('static','field','wrong'):
                b.check(rows[key]['benefit']==expected[key]['factual_minus_mode'],'Risk mismatch')
    return dict(parts=out,identity=ID,sha=sha,verifier=b.audit.sha(Path(__file__)),
                scope='Fixed factual action quotas. Positive means live beats intervention. Pairs reuse images; descriptive only. Pooled changes all values.')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);a=ap.parse_args()
    root=a.data/'ci29_ci33cfs01';b.audit.save(root/'verified.json',verify(a.data,root))
