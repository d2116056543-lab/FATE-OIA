"""Reconstruct single-branch scores from paired residuals and the exact archived parent."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from ci33_risk_verify import PARTS, PARENT, b, offset, protocol, tally, roles

ARMS=['geo','no_geo','shuffled_geo','mean_only','no_safe','static']
TESTS=['replace_static','replace_shuffled','replace_mean','replace_no_geo']
REF='5bb7699c3cb2ed2e356f0042cfe686d2866c7a386b9cdb26e40849254e3289d5'
ID='deb82efbd283d0698c663e7beafaffa100f0ae10afdf30c85b45275009c586fa'


def journal(rows,identity,history,complete):
    b.check(rows and rows[0]['event']=='init' and rows[0]['identity']==identity and
            all(r['event']!='failed' for r in rows),'Missing or failed run')
    timeline=[]
    for t in range(1,1557):
        if t in (390,391,584,1200):timeline.append(('probe',t))
        if t%100==0 or t%389 in (0,1):timeline.append(('update',t))
        if t%389==0:timeline.append(('coverage',t))
    trace=[(v['event'],v['step']) for v in rows if v['event'] in ('coverage','update','probe')]
    b.check(trace==timeline[:len(trace)] and (not complete or trace==timeline),'Unexpected order')
    for v in rows:
        if v['event']=='coverage':
            h=history[v['epoch']-1]
            b.check(all(h[k]==v[k] for k in ('step','epoch','order','n')),'Image coverage')
        if v['event']=='update':
            t=v['step'];r=t/1556;lr=.00075*min(1.,r/.08)*(.55+.45*math.cos(math.pi*max(0.,r-.08)/.92))
            b.check(v['epoch']==1+(t-1)//389 and v['n']==min(11646,30*(1+(t-1)%389)) and
                    len(v['objective'])==(1 if t<390 else 7) and np.isfinite(v['objective']).all() and
                    abs(lr-v['lr'])<1.e-12,'Schedule drift')
        if v['event']=='probe':
            s=v['stats'];t=v['step'];b.check(set(s)==set(ARMS),'Probes')
            for k,u in s.items():
                b.check(set(u)=={'out','delta','projection','scale'} and np.isfinite(list(u.values())).all() and
                        u['out']>0 and ((u['delta']==0 and u['projection']==0) if t==390 else
                        min(u['delta'],u['projection'])>0) and
                        (u['scale']==0 if k=='no_geo' or t==390 else u['scale']>0),'Disconnected branch')
    return trace[-1] if trace else None


def validate(data,root,partial=False):
    from ci33_risk_verify import manifest
    parent=root.parent/'ci29_ci33risk01';ref,history=manifest(data,parent)
    m=b.read(root/'manifest.json');pl=m['plan']
    b.check(m['identity']==ID==b.digest({k:v for k,v in m.items() if k!='identity'}) and
            m['reference']==REF and m['params']==50368 and m['arms']==ARMS and m['task_init']=='fresh' and
            not m['feature_cache'] and not m['uses_test'] and
            all(m[k]==ref[k] for k in ('seed','split','public','prior','groups','tau','pars')) and
            pl['primary']=='geo' and pl['controls']==ARMS[1:] and pl['activate']==390 and pl['steps']==1556 and
            pl['layers']==[3,7,12] and pl['cells']==96 and pl['mirror']==.25 and pl['limit']==1.5 and
            pl['gate']==dict(outer=8,cal=4,each_min=-2,outer_p=.05,max_abs_rate=.0015,
                            beat=['no_geo','shuffled_geo','static'],common_min=0,silent_min=0,
                            reported_min=0,compare_mixed='mean_only'),'Protocol drift')
    b.check({'ci33_geo.py','ci33_geo_trial.py','ci33_risk_trial.py','ci33_witness.py'}<=set(m['source']) and
            all(Path(k).name==k and b.audit.sha(Path(__file__).with_name(k))==v for k,v in m['source'].items()),'Source drift')
    rows=[json.loads(x) for x in (root/'events.jsonl').read_bytes().splitlines() if b'stdout_lost' not in x]
    last=journal(rows,m['identity'],history,not partial)
    if partial:return dict(identity=m['identity'],last=last)
    _,r,_=protocol(data,parent);e=b.read(root/'COMPLETE.json')
    ck=root/'last.pth';actual=b.audit.sha(ck) if ck.exists() else b.read(root/'remote_hashes.json')['last.pth']
    b.check(e['identity']==m['identity'] and e['n']==3124 and e['cal']==1312 and e['steps']==1556 and e['exact'] and
            e['parent']==r['trained']['original']==PARENT and r['files']['pred.npz']==REF and
            e['checkpoint']==actual and e['files']=={'pred.npz':b.audit.sha(root/'pred.npz')} and
            set(e['trained'])==set(ARMS) and len(set(e['trained'].values()))==len(ARMS) and
            not list(root.glob('*.part')) and not list(root.glob('*.incoming')),'Receipt or artifact mismatch')
    seq=[('reference',None),('outer',30),('outer',900),('outer',1800),('outer',2700),('outer',3124),
         ('measured',None),('cal',30),('cal',900),('cal',1312),('measured',None),('complete',None)]
    b.check([(v['event'],v.get('n')) for v in rows[-len(seq):]]==seq and rows[-len(seq)]['parent']==PARENT and
            [(v['part'],v['scores']) for v in rows if v['event']=='measured']==[(p,e['scores'][p]) for p in PARTS] and
            rows[-1]['scores']==e['scores'] and rows[-1]['digest']==e['files']['pred.npz'],'Journal mismatch')
    return parent,m,r,e


def gates(scores,tests,part):
    g=scores['geo'];old=scores['original']
    result=dict(action=g['f1'][0]>old['f1'][0],protected=g['f1'][2:]==old['f1'][2:],
                quota=sum(g['each'])>=(8 if part=='outer' else 4),each=min(g['each'])>=-2,
                rate=abs(g['rate'])<=.0015,common=g['common']['net']>=0,
                silent=g['silent']['net']>=0,reported=g['reported']['net']>=0,
                mixed=g['mixed']['tp']>=scores['mean_only']['mixed']['tp'])
    for k in ('no_geo','shuffled_geo','static'):result['beat_'+k]=tests[k]['tp']>0
    if part=='outer':result['prefix']=tests['original']['p']<.05
    return result


def group_scores(y,groups,base,cut,common,rows):
    bits=base>=cut;old=bits[:,2:4];truth=y[:,2:4];labels=roles(y)[:,2:4]
    scores={};hits={};ref=(old&truth).astype(int)
    masks=dict(all=np.ones_like(old),common=common,disagree=~common,common_silent=common&(labels==0),
               silent=labels==0,reported=labels!=0,support=labels==1,restriction=labels==2,mixed=labels==3)
    for k,d in rows.items():
        b.check(d.shape==(len(y),2,2) and np.isfinite(d).all() and abs(d).max()<=1.5,'Bad view residual')
        delta=(3*d[:,0].astype(float)+d[:,1,::-1].astype(float))/4
        t=base.copy();t[:,2:4]+=delta;new=t>=cut;lat=new[:,2:4]
        protected=np.r_[0:2,4:25];np.testing.assert_array_equal(t[:,protected],base[:,protected])
        quota=b.fixed_volume(t[:,2:4],old);gain=(quota&truth).astype(int)-ref
        hits[k]=gain.sum(1);q=scores[k]=dict(f1=b.count(y,new),each=gain.sum(0).tolist(),
            rate=float(new[:,:4].mean()-bits[:,:4].mean()),rate_by_side=(lat.mean(0)-old.mean(0)).tolist(),
            abs_mean=float(abs(delta).mean()),mean=delta.mean(0).tolist(),std=delta.std(0).tolist(),
            bce=float((np.logaddexp(0.,t[:,2:4])-truth*t[:,2:4]).mean()),
            class_f1=(2*(lat&truth).sum(0)/np.maximum(1,lat.sum(0)+truth.sum(0))).tolist())
        for name,mask in masks.items():
            q[name]=tally(truth,old,lat,mask);q[name]['equal']=int((gain*mask).sum())
        b.check(q['all']['net']==q['common']['net']+q['disagree']['net']==q['silent']['net']+q['reported']['net']
                and sum(q['each'])==q['silent']['equal']+q['reported']['equal'],'Broken partitions')
    tests={k:b.sign_test(hits['geo']-v,groups) for k,v in hits.items() if k!='geo'}
    return scores,tests


def verify(data,root):
    parent,m,r,e=validate(data,root);parts={};by_part={};seen=set()
    with np.load(parent/'pred.npz',allow_pickle=False) as ref,np.load(root/'pred.npz',allow_pickle=False) as f:
        b.check(set(f.files)=={p+'_'+k for p in PARTS for k in ARMS+TESTS+['names','y']},'Unexpected outputs')
        for p in PARTS:
            _,meta,y,groups,names=b.cond.load(data,p);n=len(y);cut=b.dec.logit(m['tau'])
            b.check(not seen.intersection(groups) and n=={'outer':3124,'cal':1312}[p],'Overlapping prefixes')
            seen.update(groups);np.testing.assert_array_equal(meta['tau'],m['tau'])
            for key,val in (('names',names),('y',y)):
                for src in (ref,f):np.testing.assert_array_equal(src[p+'_'+key],val)
            key=p+'_original_';v=ref[key+'views'];w=ref['original_edges']
            spec=dict(edges=w,prior=m['prior'],groups=m['groups'],mirror=.25,reflect=b.dec.PI,tau=m['tau'])
            base=b.axis.read(v[:,0],v[:,1],spec);base[:,13:]+=offset(v,spec,ref[key+'delta'])
            common=np.ones((n,2),bool)
            for kind in ('field','static'):
                alt=v.copy();alt[:,:,:4]=ref[key+kind]
                other=b.dec.signed_readout(alt[:,0],alt[:,1],w,m['prior'])
                common&=((base>=cut)==(other>=cut))[:,2:4]
            rows={'original':np.zeros((n,2,2)),**{k:f[p+'_'+k] for k in ARMS+TESTS}}
            scores,tests=group_scores(y,groups,base,cut,common,rows)
            b.check(scores['original']['f1']==r['scores'][p]['original'] and
                    {k:scores[k]['f1'] for k in ARMS+TESTS}==e['scores'][p],'F1 mismatch')
            ok=gates(scores,tests,p);by_part[p]=all(ok.values())
            parts[p]=dict(scores=scores,contrasts=tests,gates=ok,n=n,prefixes=len(set(groups)),protected_per_arm=23*n)
            for k,q in scores.items():print(p,k,q['f1'][::2],q['each'],q['all']['fix'],q['all']['harm'])
    return dict(n=3124,cal=1312,identity=m['identity'],independent_test=False,parts=parts,gates=by_part,
                eligible=all(by_part.values()),receipt=b.audit.sha(root/'COMPLETE.json'),verifier=b.audit.sha(Path(__file__)),
                scope='Repeated training-side screens. One fixed seed. No test, ensemble or features saved.')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--data',type=Path,required=True);parser.add_argument('--partial',action='store_true');a=parser.parse_args()
    if a.partial:print(validate(a.data,a.root,True))
    else:b.audit.save(a.root/'verified.json',verify(a.data,a.root))
