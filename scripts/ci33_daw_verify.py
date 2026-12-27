"""Audit signed deployment, address-only interventions, gradient boundaries and paired controls."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from ci33_risk_verify import b,manifest,protocol,offset,roles,tally,trace_gain,PARTS,PARENT
from ci33_cfs_verify import contrast

ID='c30f891c0c425b53dd7615ce3890bd28be22f9e7cb4942335185fe8e05fbbb48'
ARMS=['original','stat','sham','uncentered','side','daw']
FIELDS=['views','field','delta','changed','moments','wrong','cos','static','single','shift']
GATE=dict(outer=6,cal=3,outer_p=.05,each_min=-3,controls=['stat','sham'],common_min=0,abs_rate=.0015,
          reason_min=-2,reason_loss=.0015,side_win=.55,mean_share=.25,positive=[.2,.8],require_lateral_gain=True)


def check_probe(stats,step):
    b.check(set(stats)==set(ARMS),'Missing arm')
    if step==1:
        b.check(all(v==dict(active=False) for v in stats.values()),'Premature activation');return
    keys={'detail.'+k for k in ('role.0.weight','role.1.weight','cond.0.weight','cond.0.bias','cond.2.weight')}
    for arm,r in stats.items():
        b.check(r['max_error']<1.e-5 and 0<r['action_query']<math.inf and 0<r['action_from_witness']<math.inf,'Witness')
        if arm=='original':
            b.check('gain' not in r and 'stat' not in r,'Parent leak');continue
        b.check(set(r['stat'])=={'detail.aq'} and set(r['gain'])==keys and
                all(0<v<math.inf for v in [*r['gain'].values(),*r['stat'].values(),r['stat_loss'],r['gain_loss'],r['ratio'],r['mean_abs']])
                and abs(r['cos'])<=1.00001 and r['applied']==(arm!='stat') and
                0<r['valid']<=(2 if arm=='side' else 4),'Gradient target, finite strength, or arm mismatch')


def validate(data,root,partial=False):
    parent=root.parent/'ci29_ci33risk01';ref,history=manifest(data,parent);m=b.read(root/'manifest.json');pl=m['plan']
    b.check(m['identity']==ID==b.digest({k:v for k,v in m.items() if k!='identity'}) and
            pl['primary']=='daw' and pl['start']==390 and pl['gate']==GATE and pl['parent']==ref['plan']['parent'] and
            pl['static_weight']==.15 and pl['gain_weight']==.25 and pl['temperature']==2 and m['arms']==pl['arms']==ARMS and
            all(m[k]==ref[k] for k in ('seed','split','public','tau','calibration','pars','groups','prior','uses_test',
                                        'feature_cache','task_init','fit','outer')) and
            m['initial']=={k:ref['initial']['original'] for k in ARMS} and m['parameters']=={k:1108777 for k in ARMS} and
            {'ci33_daw.py','ci33_daw_trial.py','ci33_cfs_trial.py','ci33_mjs_trial.py','ci33_witness.py'}<=set(m['source']) and
            all(Path(k).name==k and b.audit.sha(Path(__file__).with_name(k))==v for k,v in m['source'].items()),'Source or protocol drift')
    rows=[json.loads(t) for t in (root/'events.jsonl').read_bytes().splitlines() if b'stdout_lost' not in t]
    b.check(rows[0]['event']=='init' and rows[0]['identity']==ID and not any(r['event']=='failed' for r in rows),'Run failed')
    seq=[];seen=[];probes={}
    for t in range(1,1557):
        if t in (1,390,584,1200):seq.append(('probe',t))
        if t%100==0 or t%389 in (0,1):seq.append(('update',t))
        if t%389==0:seq.append(('coverage',t))
    for row in rows:
        kind=row['event']
        if kind not in ('update','coverage','probe'):continue
        t=row['step'];seen.append((kind,t))
        if kind=='probe':check_probe(row['stats'],t);probes[str(t)]=row['stats']
        if kind=='coverage':
            prev=history[t//389-1]
            b.check(all(row[k]==prev[k] for k in ('order','n','step','epoch')) and
                    row['totals']==({k:prev['pairs'] for k in ARMS} if t>389 else {}),'Coverage or pair budget')
        if kind=='update':
            a=t/1556;lr=.00075*min(1.,a/.08)*(.55+.45*math.cos(math.pi*max(0.,a-.08)/.92));obj=row['objective']
            b.check(len(obj)==len(ARMS) and np.isfinite(obj).all() and (t>389 or len(set(obj))==1) and
                    abs(row['lr']-lr)<1.e-12 and row['epoch']==(t-1)//389+1 and row['n']==min(11646,30*((t-1)%389+1)),'Schedule')
    b.check(seen==seq[:len(seen)] and (partial or seen==seq),'Partial or repeated steps')
    if partial:return dict(last=seen[-1] if seen else None,probes=list(probes),identity=ID)
    e=b.read(root/'COMPLETE.json');ck=root/'last.pth';actual=b.audit.sha(ck) if ck.exists() else b.read(root/'remote_hashes.json')['last.pth']
    b.check(e['identity']==ID and e['n']==3124 and e['cal']==1312 and e['steps']==1556 and e['exact'] and
            e['checkpoint']==actual and set(e['files'])=={'pred.npz','gradients.json','alignment.json'} and
            all(b.audit.sha(root/k)==v for k,v in e['files'].items()) and set(e['trained'])==set(ARMS) and
            len(set(e['trained'].values()))==len(ARMS) and e['trained']['original']==PARENT and
            not list(root.glob('*.part')) and not list(root.glob('*.incoming')),'Archive integrity')
    tail=[('reference',None),('outer',30),('outer',900),('outer',1800),('outer',2700),('outer',3124),('measured',None),
          ('cal',30),('cal',900),('cal',1312),('measured',None),('complete',None)]
    b.check([(r['event'],r.get('n')) for r in rows[-len(tail):]]==tail and rows[-len(tail)]['parent']==PARENT and
            [(r['part'],r['scores']) for r in rows if r['event']=='measured']==[(p,e['scores'][p]) for p in PARTS] and
            rows[-1]['scores']==e['scores'] and rows[-1]['digest']==e['files']['pred.npz'] and
            probes['390']==b.read(root/'gradients.json') and probes['584']==b.read(root/'alignment.json'),'Final records')
    protocol(data,parent);return m,e,probes


def gate(part,scores,details,tests):
    base=scores['original'];q=scores['daw'];d=details['daw'];a,r=q['equal_tp'];t=d['within'];orig=details['original']
    return dict(macro=q['f1'][0]>base['f1'][0],action_quota=a>=GATE[part],minimum=min(d['gain'][:4])>=GATE['each_min'],
                beats_controls=all(tests[k]['tp']>0 for k in GATE['controls']),common=d['common']['net']>=0,
                prefix=(part!='outer' or tests['original']['p']<.05),rate=abs(d['rate'])<=.0015,
                reason_quota=r>=-2,reason_macro=q['f1'][2]>=base['f1'][2]-.0015,
                reason_pre=all(d[k][2]>=orig[k][2]-.0015 for k in ('raw','projected')),
                address=t['lateral']['tp']>orig['within']['lateral']['tp'],
                sign=all(.2<=v<=.8 for v in t['fraction_positive']),offset=max(t['squared_mean_share'])<.25,
                difficult=all(t['pairs'][i]['n']>0 and t['pairs'][i]['delta']>=.55 and
                              t['pairs'][i]['live']>orig['within']['pairs'][i]['live'] for i in (2,3)))


def partition(m,e,part,d,y,g):
    tau=np.asarray(m['tau']);cut=b.dec.logit(tau);n=len(y);z={};aux={};ctrl={};local={}
    mu,w=[np.asarray(m['pars'][j])[13:,1::2] for j in ('mean','coef')]
    for k in ARMS:
        u={j:d[k+'_'+j] for j in FIELDS};v=u['views'];edges=d[k+'_edges'];dx=u['delta']
        b.check(v.shape==(n,2,25) and u['moments'].shape==(n,12,2) and dx.shape==(n,12) and edges.shape==(4,21) and
                all(u[j].shape==(n,2,4) for j in FIELDS if j not in ('views','delta','moments')) and
                u['changed'].dtype==np.uint8 and u['changed'].max()<=96 and abs(u['cos']).max()<=1.00001 and
                all(np.isfinite(t).all() for t in u.values()) and np.array_equal(np.sign(edges),
                np.eye(4)[b.OWNER].T*np.where(np.arange(21)<15,1.,-1.)),'Readout schema')
        np.testing.assert_allclose(((u['moments']-mu)*w).sum(2).clip(-1.5,1.5),dx,atol=2.e-12,rtol=0)
        np.testing.assert_allclose(u['single'],v[:,:,:4]+u['shift'],rtol=0,atol=1.e-5)
        spec=dict(edges=edges,prior=m['prior'],tau=m['tau'],groups=m['groups'],mirror=.25,reflect=b.dec.PI)
        def signed(t):return b.dec.signed_readout(t[:,0],t[:,1],edges,m['prior'])
        a=signed(v);t=b.axis.read(v[:,0],v[:,1],spec);np.testing.assert_array_equal(t[:,:4],a[:,:4])
        local[k]=b.dec.combine(v[:,0].astype(float),v[:,1].astype(float))
        aux[k]=dict(raw=b.count(y,a>=cut),projected=b.count(y,t>=cut),changes=u['changed'].mean((0,1)).tolist())
        t[:,13:]+=offset(v,spec,dx);z[k]=t;ctrl[k]={}
        b.check(b.count(y,t>=cut)==e['scores'][part][k],'Scores')
        for j in ('single','static','field','wrong'):
            vv=v.copy();vv[:,:,:4]=u[j];ctrl[k][j]=signed(vv)[:,:4]
    before=z['original']>=cut;old=before[:,:4];truth=y[:,:4];quota={};code=roles(y);side=np.arange(4)>=2
    common=(old==(ctrl['original']['field']>=cut[:4]))&(old==(ctrl['original']['static']>=cut[:4]))
    b.check(int((common&(old!=truth)).sum())==(1957 if part=='outer' else 898),'Common-error population')
    out=b.score(z['original'],z,y,g,tau,4000);scores=out['scores']
    for k,t in z.items():
        pred=t[:,:4]>=cut[:4];q=scores[k];quota[k]=(b.fixed_volume(t,before)&y).astype(int)
        gain=(quota[k]-quota['original']).sum(0);b.check(q['equal_tp']==[int(gain[:4].sum()),int(gain[4:].sum())],'Volume')
        row=aux[k];row.update(gain=gain.tolist(),rate=float(pred.mean()-old.mean()),rate_per_class=(pred.mean(0)-old.mean(0)).tolist())
        for name,keep in [('common',common),('disagree',~common),('silent',side&(code==0)),('reported',side&(code>0)),('mixed',code==3)]:
            row[name]=tally(truth,old,pred,keep)
        b.check(row['common']['net']+row['disagree']['net']==q['corrected'][0]-q['harmed'][0],'Change tally')
        row['within']=contrast(ctrl[k]['single'],t[:,:4],y,cut[:4],g,quota=old,ref=ctrl['original']['single'])
        row['own_quota']=contrast(ctrl[k]['single'],t[:,:4],y,cut[:4],g)['benefit']
        row['joint_gain']=contrast(ctrl[k]['static'],t[:,:4],y,cut[:4],g,quota=old)['benefit']
        print(part,k,q['f1'][::2],q['equal_tp'],row['common']['net'],row['within']['benefit'])
    tests={k:b.sign_test((quota['daw']-v)[:,:4].sum(1),g) for k,v in quota.items() if k!='daw'}
    out.update(n=n,prefixes=len(set(g)),details=aux,tests=tests,gates=gate(part,scores,aux,tests),ledger=trace_gain(y,z,local,cut))
    return out


def verify(data,root):
    m,e,probes=validate(data,root);parts={};prefixes=set();ref=root.parent/'ci29_ci33risk01/pred.npz'
    fields={'names','y'}|{k+'_'+j for k in ARMS for j in FIELDS}
    with np.load(root/'pred.npz',allow_pickle=False) as f,np.load(ref,allow_pickle=False) as previous:
        edges={k+'_edges':f[k+'_edges'] for k in ARMS}
        b.check(set(f.files)==set(edges)|{p+'_'+j for j in fields for p in PARTS},'Wrong output set')
        for part in PARTS:
            _,meta,y,g,names=b.cond.load(data,part);d={j:f[part+'_'+j] for j in fields};d.update(edges)
            np.testing.assert_array_equal(meta['tau'],m['tau']);np.testing.assert_array_equal(d['names'],names);np.testing.assert_array_equal(d['y'],y)
            for j in FIELDS:
                if j not in ('single','shift'):np.testing.assert_array_equal(d['original_'+j],previous[part+'_original_'+j])
            parts[part]=partition(m,e,part,d,y,g);b.check(not set(g)&prefixes,'Prefix overlap');prefixes.update(g)
    gates={k:all(v['gates'].values()) for k,v in parts.items()}
    return dict(identity=ID,n=3124,cal=1312,steps=1556,independent_test=False,primary='daw',receipt=b.audit.sha(root/'COMPLETE.json'),
                verifier=b.audit.sha(Path(__file__)),parts=parts,probes=probes,gates=gates,eligible=all(gates.values()),
                scope='Matched single-model pilot only. All arms share prefix pairs and fixed original quotas for within-head comparisons.')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--partial',action='store_true');a=ap.parse_args()
    if a.partial:print(validate(a.data,a.root,True))
    else:b.audit.save(a.root/'verified.json',verify(a.data,a.root))
