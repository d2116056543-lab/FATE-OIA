"""Read-only audit of the seven independent single-head supervision runs."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from ci33_steer_verify import b,offset
from ci33_witness_verify import archive
from ci33_moments import grammar,population


ID='fa061bcf33ecb0fc8196ef63212abc9e2d0fffa653167a4fc949cc282e6a4bfc'
ARMS=['original','write','net','role','unstrat','permuted','direction']
CONTROLS=['original','write','unstrat','permuted','direction']
PARENT='0a748ed2db922ad9297da052df107c3c5a873419a5cec670417d3435ecf380b3'
WRITE='8ef89f3220f42c5da71026c796fd524f85756d026ae62d3841edb4786c9e8b43'
PARTS=('outer','cal')


def verify_table(y,table):
    counts=np.zeros((4,5,2),int);budget=[]
    for j in range(4):
        cols=[j] if j<2 else [2,3];bits=y[:,cols].ravel()
        def role(sign):
            return np.stack([y[:,4:][:,(b.OWNER==k)&sign].any(1) for k in cols],1).ravel()
        s=role(np.arange(21)<15);r=role(np.arange(21)>=15)
        for i,mask in enumerate((~(s|r),s|r,r,s,np.ones_like(s))):
            counts[j,i]=np.bincount(bits[mask].astype(int),minlength=2)
        both=(s&(min(counts[j,3])>=20))|(r&(min(counts[j,2])>=20))
        budget.append(1+.5*both.mean())
    np.testing.assert_array_equal(counts,table['counts'])
    valid=counts.min(2)>=20;valid[:,:2]=True
    np.testing.assert_array_equal(valid,table['valid'])
    np.testing.assert_allclose(np.clip(np.log(counts[...,1]+1.)-np.log(counts[...,0]+1.),-3.5,3.5),
                               table['beta'],rtol=0,atol=5.e-15)
    np.testing.assert_allclose(budget,table['unstrat'],rtol=0,atol=1.e-15)


def manifest(data,root):
    m=b.read(root/'manifest.json');_,meta,y,_,names=b.cond.load(data,'outer');tau=np.asarray(meta['tau'])
    baseline,_,extra,history=archive(data/'ci29_ci33fine01',y,names,tau)
    b.check(m['identity']==ID==b.digest({k:v for k,v in m.items() if k!='identity'}) and
            m['arms']==ARMS and m['plan']['primary']=='direction' and m['plan']['controls']==CONTROLS and
            m['plan']['parent']==baseline['plan'] and all(m[k]==baseline[k] for k in ['seed','split','tau']) and
            not m['uses_test'] and not m['feature_cache'] and m['task_init']=='fresh' and
            m['fit']==11646 and m['outer']==3124 and m['public']==baseline['frozen'],'Protocol')
    b.check(set(m['initial'])==set(m['parameters'])==set(ARMS) and len(set(m['initial'].values()))==1 and
            set(m['parameters'].values())=={1108777} and {'ci33_risk.py','ci33_risk_trial.py','ci33_mjs_trial.py',
            'ci33_align.py','ci33_witness.py'}<=set(m['source']) and all(Path(k).name==k and
            b.audit.sha(Path(__file__).with_name(k))==v for k,v in m['source'].items()),'Source or initialization')
    src=root.parent/'ci29_ci33bpe01/COMPLETE.json'
    b.check(m['calibration']==b.audit.sha(src)=='f2f6b64b494fc6ff24dd8769080b0c11ea5081856f09be18bc2b8ba5fde6798e'
            and m['pars']==b.read(src)['params']['bipolar'],'Different mass fit')
    yfit=population(data,'outer');verify_table(yfit,m['strata'])
    b.check(m['groups']==grammar(yfit)[:2] and np.array_equal(m['prior'],extra['prior']),'Priors')
    return m,history


def journal(rows,history,final=False):
    b.check(rows and rows[0]['event']=='init' and rows[0]['identity']==ID and
            not any(r['event']=='failed' for r in rows),'Journal failure')
    expected=sorted({*range(100,1557,100),*[389*i+1 for i in range(4)],*[389*i for i in range(1,5)]})
    updates=[r for r in rows if r['event']=='update'];cov=[r for r in rows if r['event']=='coverage']
    b.check([u['step'] for u in updates]==expected[:len(updates)] and len(cov)<=min(4,len(history)),'Step order')
    trace=[(r['event'],r['step']) for r in rows if r['event'] in ('update','coverage','probe')]
    timeline=[]
    for step in sorted(set(expected)|{584}):
        if step in (1,390,584,1200):timeline.append(('probe',step))
        if step in expected:timeline.append(('update',step))
        if step%389==0:timeline.append(('coverage',step))
    b.check(trace==timeline[:len(trace)],'Out-of-order gradient or image evidence')
    for u in updates:
        t=u['step'];r=t/1556.;lr=.00075*min(1.,r/.08)*(.55+.45*math.cos(math.pi*max(0.,r-.08)/.92))
        b.check(len(u['objective'])==len(ARMS) and np.isfinite(u['objective']).all() and abs(lr-u['lr'])<1.e-12 and
                u['epoch']==(t-1)//389+1 and u['n']==min(11646,30*((t-1)%389+1)) and
                (t>389 or len(set(u['objective']))==1),'Schedule or unequal warm-up')
    for i,(a,h) in enumerate(zip(cov,history)):
        b.check(all(a[k]==h[k] for k in ['order','epoch','step','n']) and
                a['totals']==({k:h['pairs'] for k in ARMS} if i else {}),'Image order or pair budget')
    probes=[r for r in rows if r['event']=='probe'];steps=[1,390,584,1200]
    b.check([r['step'] for r in probes]==steps[:len(probes)],'Probe count')
    for row in probes:
        d=row['stats'];b.check(set(d)==set(ARMS),'Probe arms')
        if row['step']==1:
            b.check(all(v==dict(active=False) for v in d.values()),'Premature activation');continue
        b.check(d['original']['max_error']<1.e-5 and all(d[k]['max_error']<1.e-5 and
                d[k]['terminal_leak']==0 and d[k]['terminal_gradient']==0 and d[k]['action_query']>0 and
                d[k]['shared']>0 and d[k]['relative_change']>0 for k in ARMS[1:]),'Deployment gradient')
        for k in ARMS[-3:]:
            v=d[k];b.check(0<v['path_ratio']<math.inf and v['radial']<1.e-4 and not v['leak'] and
                           abs(v['cos_to_task'])<=1.00001 and v['dir_loss']>0 and
                           (k=='permuted' or v['changed']==0),'Auxiliary gradient')
    if final:
        b.check(len(cov)==len(probes)==len(history)==4 and len(updates)==len(expected) and rows[-1]['event']=='complete' and
                sum(r['stats']['permuted']['changed'] for r in probes[1:])>0,'Missing training evidence')
        for part,seq in [('outer',[30,900,1800,2700,3124]),('cal',[30,900,1312])]:
            b.check([r['n'] for r in rows if r['event']==part]==seq,'Evaluation coverage')
    return {str(r['step']):r['stats'] for r in probes}


def protocol(data,root,partial=False):
    m,history=manifest(data,root)
    rows=[json.loads(s) for s in (root/'events.jsonl').read_bytes().splitlines() if b'stdout_lost' not in s]
    probes=journal(rows,history,not partial)
    if partial:return dict(steps=list(probes),last=rows[-1]['event'],identity=ID)
    e=b.read(root/'COMPLETE.json');ck=root/'last.pth'
    actual=b.audit.sha(ck) if ck.exists() else b.read(root/'remote_hashes.json')['last.pth']
    b.check(e['checkpoint']==actual and e['identity']==ID and e['n']==3124 and e['cal']==1312 and e['exact'] and
            e['steps']==1556 and set(e['trained'])==set(ARMS) and len(set(e['trained'].values()))==len(ARMS) and
            e['trained']['original']==PARENT and rows[-1]['scores']==e['scores'] and rows[-1]['digest']==e['files']['pred.npz'] and
            set(e['files'])=={'pred.npz','gradients.json','alignment.json'} and all(b.audit.sha(root/k)==v for k,v in e['files'].items())
            and not list(root.glob('*.part')) and not list(root.glob('*.incoming')),'Receipt or weights')
    b.check([(r['write'],r['write_exact']) for r in rows if r['event']=='reference']==
            [(e['trained']['write'],e['trained']['write']==WRITE)],'Write reference receipt')
    b.check(probes['390']==b.read(root/'gradients.json') and probes['584']==b.read(root/'alignment.json') and
            [(r['part'],r['scores']) for r in rows if r['event']=='measured']==[(p,e['scores'][p]) for p in PARTS],
            'Probe or score record')
    return m,e,probes


def tally(truth,old,new,mask):
    changed=(new!=old)&mask;fix=changed&(new==truth);harm=changed&(old==truth)
    return dict(n=int(mask.sum()),errors=int(((old!=truth)&mask).sum()),positive=int((truth&mask).sum()),
                tp=int((truth&mask&new).sum()),fix=int(fix.sum()),harm=int(harm.sum()),net=int(fix.sum()-harm.sum()))


def geometry(cos,y):
    u=.75*cos[:,0]+.25*cos[:,1,[0,1,3,2]];r=y[:,19:].reshape(-1,2,3).any(2)
    s=y[:,13:19].reshape(-1,2,3).any(2);a=y[:,2:4];v=u[:,2:4]
    pos=v[r&s&a];neg=np.sort(v[r&~a]);b.check(len(pos)>0 and len(neg)>0,'Insufficient conflicts')
    better=np.searchsorted(neg,pos,'left');equal=np.searchsorted(neg,pos,'right')-better
    return dict(positives=len(pos),negatives=len(neg),mixed_auc=float((better+.5*equal).mean()/len(neg)),
                reported_gap=float(v[(r|s)&a].mean()-v[(r|s)&~a].mean()),
                silent_gap=float(v[~(r|s)&a].mean()-v[~(r|s)&~a].mean()))


def gate(scores,details,comparisons,outer):
    base=scores['original'];q=scores['direction'];d=details['direction'];a,r=q['equal_tp']
    controls=['unstrat','permuted']
    test=dict(action=q['f1'][0]>base['f1'][0],reason=q['f1'][2]>=base['f1'][2],quota=a>=(8 if outer else 4) and r>=0,
              write=a>=scores['write']['equal_tp'][0],specific=all(comparisons[k]['tp']>0 for k in controls),
              mixed=all(d['mixed']['tp']>details[k]['mixed']['tp'] for k in controls),
              common=d['common']['net']>0,silent=d['silent']['net']>0,reported=d['reported']['net']>=-4,
              rate=abs(d['rate'])<=.0015,raw=d['pre_projection'][2]>=details['write']['pre_projection'][2])
    if outer:test['prefix']=comparisons['original']['p']<.05
    return test


def quota_flow(scores,old,truth,codes):
    # Compare a global, per-action quota to the same quota fixed separately in each stratum.
    # The label-defined version is diagnostic only. No stratum enters the predictor.
    global_bits=b.fixed_volume(scores,old);within=np.zeros_like(old);rows={}
    for code in range(4):
        keep=codes==code
        for j in range(4):
            i=np.flatnonzero(keep[:,j]);ix=i[np.argsort(-scores[i,j],kind='stable')]
            within[ix[:int(old[i,j].sum())],j]=True
        def totals(x):return (x&keep).sum(0)
        np.testing.assert_array_equal(totals(within),totals(old))
        rows[str(code)]=dict(n=totals(keep).tolist(),positive=totals(truth).tolist(),
             moved=(totals(global_bits)-totals(old)).tolist(),
             within=(totals(within&truth)-totals(old&truth)).tolist(),
             between=(totals(global_bits&truth)-totals(within&truth)).tolist())
    total=lambda key:np.asarray([v[key] for v in rows.values()]).sum(0)
    np.testing.assert_array_equal(total('moved'),np.zeros(4))
    delta=(global_bits&truth).sum(0)-(old&truth).sum(0)
    np.testing.assert_array_equal(total('within')+total('between'),delta)
    return dict(global_gain=delta.tolist(),within=total('within').tolist(),between=total('between').tolist(),rows=rows)


def roles(bits):
    mask=np.arange(21)<15
    def hit(sel):return np.stack([bits[:,4:][:,(b.OWNER==j)&sel].any(1) for j in range(4)],1)
    return hit(mask).astype(int)+2*hit(~mask)


def trace_gain(y,z,local,cut):
    # Each head is evaluated with and without its OWN terminal message, never hybrid logits.
    ref=z['original']>=cut;truth=y[:,:4];old=ref[:,:4];out={}
    groups=dict(annotation=roles(y),reference_prediction=roles(ref))
    for k,t in z.items():
        active=t[:,:4];q=b.fixed_volume(active,old);plain=b.fixed_volume(local[k],old)
        before=local[k]>=cut[:4];after=active>=cut[:4]
        effect=((q&truth).sum(0)-(plain&truth).sum(0))
        raw_tp=(plain&truth).sum(0)
        out[k]=dict(raw_tp=raw_tp.tolist(),effect=effect.tolist(),
                    flips=tally(truth,before,after,np.ones_like(old)),
                    flow={key:quota_flow(active,old,truth,code) for key,code in groups.items()})
    parent=out['original']
    for row in out.values():
        direct=np.subtract(row['raw_tp'],parent['raw_tp']);message=np.subtract(row['effect'],parent['effect'])
        np.testing.assert_array_equal(direct+message,row['flow']['annotation']['global_gain'])
        row.update(direct_delta=direct.tolist(),message_delta=message.tolist())
    return out


def partition(data,m,e,part,d,ref):
    _,meta,y,g,names=b.cond.load(data,part);n=len(y);cut=b.dec.logit(m['tau']);tau=np.asarray(m['tau'])
    np.testing.assert_array_equal(meta['tau'],tau);np.testing.assert_array_equal(d['names'],names)
    np.testing.assert_array_equal(d['y'],y);control={};geometry_report={};z={};pre={};before_mass={};local={}
    for key in ['views','delta']:np.testing.assert_array_equal(d['original_'+key],ref[part+'_'+key])
    for k in ARMS:
        v=d[k+'_views'];dx=d[k+'_delta'];w=d[k+'_edges']
        b.check(v.shape==(n,2,25) and dx.shape==(n,12) and w.shape==(4,21) and np.isfinite(w).all() and
                np.isfinite(v).all() and np.isfinite(dx).all() and abs(dx).max()<=1.5 and
                np.array_equal(np.sign(w),np.eye(4)[b.OWNER].T*np.where(np.arange(21)<15,1.,-1.)),'Invalid readout')
        spec=dict(edges=w,prior=m['prior'],tau=m['tau'],groups=m['groups'],mirror=.25,reflect=b.dec.PI)
        raw=b.dec.signed_readout(v[:,0],v[:,1],w,m['prior']);pre[k]=b.count(y,raw>=cut)
        mixed=b.dec.signed_readout(v[:,0],v[:,1],w,m['prior'],mode='mirror_only');local[k]=mixed[:,:4]
        np.testing.assert_allclose(local[k]+np.logaddexp(0.,mixed[:,4:])@w.T,raw[:,:4],rtol=0,atol=2.e-12)
        t=b.axis.read(v[:,0],v[:,1],spec);before_mass[k]=b.count(y,t>=cut)
        np.testing.assert_array_equal(raw[:,:4],t[:,:4]);t[:,13:]+=offset(v,spec,dx);z[k]=t
        b.check(b.count(y,t>=cut)==e['scores'][part][k],'Deployment score mismatch '+k)
        if k not in CONTROLS:continue
        moments=d[k+'_moments'];pars=[np.asarray(m['pars'][j])[13:,1::2] for j in ('mean','coef')]
        b.check(moments.shape==(n,12,2) and np.isfinite(moments).all() and moments.min()>=-1.e-9,'Patch moments')
        np.testing.assert_allclose(((moments-pars[0])*pars[1]).sum(2).clip(-1.5,1.5),dx,atol=2.e-12,rtol=0)
        c=d[k+'_changed'];co=d[k+'_cos']
        b.check(c.shape==co.shape==(n,2,4) and c.dtype==np.uint8 and c.max()<=96 and np.isfinite(co).all()
                and abs(co).max()<1.00001,'Invalid address or direction')
        geometry_report[k]=dict(**geometry(co,y),mean_changed=float(c.mean()))
        control[k]={}
        for j in ('field','static','wrong'):
            other=d[k+'_'+j];b.check(other.shape==(n,2,4) and np.isfinite(other).all(),'Missing intervention')
            x=v.copy();x[:,:,:4]=other
            control[k][j]=b.dec.signed_readout(x[:,0],x[:,1],w,m['prior'])[:,:4]
    base=z['original'];before=base>=cut;old=before[:,:4];truth=y[:,:4]
    common=(old==(control['original']['static']>=cut[:4]))&(old==(control['original']['field']>=cut[:4]))
    b.check(int((common&(old!=truth)).sum())==(1957 if part=='outer' else 898),'Reference disagreement')
    report=np.stack([y[:,4:][:,b.OWNER==j].any(1) for j in range(4)],1);side=np.arange(4)>=2
    co=y[:,13:19].reshape(n,2,3).any(2)&y[:,19:].reshape(n,2,3).any(2)
    masks=dict(common=common,common_silent=common&~report,disagree=~common,front_silent=~side&~report,
               silent=side&~report,reported=side&report,mixed=np.pad(co,((0,0),(2,0))))
    result=b.score(base,z,y,g,tau,4000);details={};quota={}
    for k,t in z.items():
        bits=t>=cut;new=bits[:,:4];q=result['scores'][k];quota[k]=(b.fixed_volume(t,before)&y).astype(int)
        gain=(quota[k]-quota['original']).sum(0)
        b.check(q['equal_tp']==[int(gain[:4].sum()),int(gain[4:].sum())],'Equal-budget disagreement')
        row=details[k]={name:tally(truth,old,new,mask) for name,mask in masks.items()}
        row.update(pre_projection=pre[k],before_mass=before_mass[k],gain=gain.tolist(),rate=float(new.mean()-old.mean()),
                   rate_by_action=(new.mean(0)-old.mean(0)).tolist())
        b.check(row['common']['net']+row['disagree']['net']==q['corrected'][0]-q['harmed'][0],'Position totals')
        if k in control:
            row['interventions']={}
            for j,x in control[k].items():
                yalt=x>=cut[:4];fixed=b.fixed_volume(np.c_[x,t[:,4:]],bits)[:,:4]
                row['interventions'][j]=dict(action=b.count(y,np.c_[yalt,bits[:,4:]])[0],
                    factual_quota_gain=int((new&truth).sum()-(fixed&truth).sum()),
                    factual_net=int((yalt!=truth).sum()-(new!=truth).sum()))
        print(part,k,q['f1'][::2],q['equal_tp'],row['common']['net'],row['silent']['net'],row['reported']['net'])
    tests={k:b.sign_test((quota['direction']-t)[:,:4].sum(1),g) for k,t in quota.items() if k!='direction'}
    ledger=trace_gain(y,z,local,cut)
    for k,row in ledger.items():
        np.testing.assert_array_equal(row['flow']['annotation']['global_gain'],details[k]['gain'][:4])
    result.update(n=n,prefixes=len(set(g)),details=details,geometry=geometry_report,contrasts=tests,ledger=ledger,
                  gates=gate(result['scores'],details,tests,part=='outer'))
    return result,set(g)


def verify(data,root):
    m,e,probes=protocol(data,root);parts={};prefixes=set();ref=root.parent/'ci29_ci33steer01/pred.npz'
    b.check(b.audit.sha(ref)=='417f74bb84c7f725834b2d71da9383725e38b2a7a18d8a8c21e48881ccdf3e34','Reference archive')
    fields={'names','y'}|{k+'_'+j for k in ARMS for j in ['views','delta']}
    fields|={k+'_'+j for k in CONTROLS for j in ['cos','field','static','wrong','changed','moments']}
    with np.load(root/'pred.npz',allow_pickle=False) as f,np.load(ref,allow_pickle=False) as previous:
        edges={k+'_edges':f[k+'_edges'] for k in ARMS}
        b.check(set(f.files)==set(edges)|{p+'_'+j for j in fields for p in PARTS},'Wrong output set')
        for part in PARTS:
            d={j:f[part+'_'+j] for j in fields};d.update(edges)
            parts[part],g=partition(data,m,e,part,d,previous)
            b.check(not g&prefixes,'Prefix overlap');prefixes.update(g)
    gates={p:all(r['gates'].values()) for p,r in parts.items()};gates['write_reproduced']=e['trained']['write']==WRITE
    return dict(identity=ID,n=3124,cal=1312,steps=e['steps'],independent_test=False,primary='direction',
                receipt=b.audit.sha(root/'COMPLETE.json'),verifier=b.audit.sha(Path(__file__)),parts=parts,probes=probes,
                gates=gates,eligible=all(gates.values()),scope='Training-side only. One seed. No test-based selection or ensemble.')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--partial',action='store_true');a=parser.parse_args()
    if a.partial:print(protocol(a.data,a.root,True))
    else:b.audit.save(a.root/'verified.json',verify(a.data,a.root))
