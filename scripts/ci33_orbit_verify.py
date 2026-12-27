'''Read-only endpoint and exposure audit; no fitting or oracle selection.'''
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from ci33_pivot_verify import prepare, shifted, decode, comparison, b, protocol, PARTS, PARENT, STATES
from ci33_reversal import explain_gap
from ci33_cfs_verify import contrast
from ci33_mass import project
from ci33_mid_probe import digest_state,object_sha256,shuffled,prepare as split


ID='947b168a7f5fcadf767ffc37d621a2bade77b46cf881be9e55b06aa36c1d95d9'
ANCHOR='ad25c5da96c982e4043e72d3c5f6afadd88cd580095cf81d50c46436245c6514'
ACT=['plain','opposite','orbit','no_anchor']
EXP=['local','opposite','orbit','within']
PIVOT='ab605739d9729f04bcf9f734cc074312d489d76702319cd89d83053f57d687b4'


def compare_edits(z,y,g,tau):
    cut=b.dec.logit(tau);base=z['original'];out={}
    for name,cols,prior,comparators in [('address',slice(2,4),'original',('a_plain','a_opposite','a_no_anchor')),
                                        ('allocation',slice(13,25),'action_only',('r_local','r_opposite','r_within'))]:
        first=z[prior][:,cols];goal=z['orbit'][:,cols];left=goal-first;results={}
        for k in comparators:
            alt=z[k][:,cols];right=alt-first
            def norm(x):return np.linalg.norm(x,axis=0)
            x=left-left.mean(0);r=right-right.mean(0)
            denom=norm(x)*norm(r)
            corr=np.divide((x*r).sum(0),denom,out=np.zeros_like(denom),where=denom!=0)
            pred=goal>=cut[cols];ref=alt>=cut[cols];truth=y[:,cols]
            fix=(pred!=ref)&(truth==pred);harm=(pred!=ref)&(truth==ref)
            results[k]=dict(centered_correlation=corr.tolist(),valid=(denom>0).tolist(),
                            rms_difference=np.sqrt(np.mean((goal-alt)**2,0)).tolist(),
                            corrected=int(fix.sum()),harmed=int(harm.sum()),compared_prefixes=len(set(g[(pred!=ref).any(1)])))
        out[name]=results
    for k in ('orbit','a_plain','a_opposite','a_no_anchor'):
        out[k]=contrast(base[:,:4],z[k][:,:4],y,cut[:4],g,quota=base[:,:4]>=cut[:4])
    out['live_vs_static']=contrast(z['a_static'][:,:4],z['orbit'][:,:4],y,cut[:4],g,
                                     quota=base[:,:4]>=cut[:4],ref=base[:,:4])
    return out


def counts(data,m,stop):
    _,fit,cal,outer,y,g=split(data);ids=shuffled(fit,m['plan']['seed']);order=np.asarray(ids)
    b.check(object_sha256(ids)==m['order'] and len(set(ids))==11646 and not set(g[ids])&set(g[outer+cal]),'Training membership')
    total={};active=np.zeros(12,int);positive=np.zeros(12,int);unique=[set() for _ in active]
    for i in range(0,stop,30):
        ix=order[i:min(i+30,stop)];a=y[ix];a=np.vstack((a,a[:,b.dec.PI]));group=np.tile(g[ix],2)
        mask=group[:,None]!=group[None,:];side=a[:,2:4];reason=a[:,13:]
        own=side[:,[0]*3+[1]*3+[0]*3+[1]*3]
        def pairs(x,valid):return ((x[:,None]>x[None,:])&valid).sum((0,1))
        A=pairs(side,mask[:,:,None]);eligible=(reason[:,None]>reason[None,:])&mask[:,:,None]&(own[:,None]==own[None,:])
        R=eligible.sum((0,1));active+=(R>0);positive+=reason.sum(0)
        for j,seen in enumerate(unique):seen.update(group[eligible[:,:,j].any(1)].tolist())
        r=reason.reshape(-1,4,3).sum(-1);T=(r*(3-r)).sum(0)
        for key,vals in [('a_'+k,A) for k in ACT]+[('r_'+k,T if k=='within' else R) for k in EXP]:
            total[key]=total.get(key,0)+vals
    coverage=dict(native_positive=y[order[:stop],13:].sum(0).tolist(),with_reflection=positive.tolist(),
                  active_batches=active.tolist(),positive_prefixes_paired=[len(u) for u in unique])
    return {k:t.tolist() for k,t in total.items()},coverage


def check_fit(data,root,partial,identity=ID):
    m=b.read(root/'manifest.json');plan=m['plan']
    b.check(identity in (ID,ANCHOR) and m['identity']==identity==object_sha256({k:v for k,v in m.items() if k!='identity'}) and
            m['weight']==PARENT and m['public']==b.read(data/'ci29_ci33fine01/manifest.json')['frozen'] and
            plan['act']==ACT and plan['exp']==EXP and not plan['test'] and not plan['cache'] and
            all(b.audit.sha(Path(__file__).with_name('ci33_'+k+'.py'))==v for k,v in m['scripts'].items()),'Protocol drift')
    rows=[json.loads(u) for u in (root/'events.jsonl').read_bytes().splitlines() if b'stdout_lost' not in u]
    b.check(rows[0]['event']=='init' and rows[0]['identity']==identity,'Missing identity')
    state=torch.load(root/'fit.pth',map_location='cpu',weights_only=True);n=state['n'];w=state['nets']
    b.check(state['id']==identity and 0<n<=11646 and (n==11646 or n%600==0 or n==30),'Checkpoint position')
    exp={'act.'+k for k in ACT}|{'exp.'+k for k in EXP}
    b.check(set(w)==exp and all(torch.isfinite(v).all() and v.norm()>0 for v in w.values()) and
            not w['act.plain'][1].count_nonzero() and w['act.orbit'][1].norm()>0 and
            all(int(u['step'])==(n+29)//30 for u in state['opt']['state'].values()) and len(state['opt']['state'])==8,
            'Inactive branch or optimizer step')
    b.check(m['init']==digest_state({k:torch.zeros_like(v) for k,v in w.items()}),'Initialization')
    expected,coverage=counts(data,m,n)
    b.check(expected=={k:v.tolist() for k,v in state['pairs'].items()},'Pair exposure')
    seq=[];eval_rows=[];probes={};trained=[];resumes=0
    for r in rows:
        if r['event']=='resume':
            b.check(r['n']==seq[-1][1],'Unaccounted resume')
            eval_rows=[];trained=[];resumes+=1
        if r['event']=='fit':
            t=r['step'];seq.append((t,r['n']))
            b.check(set(r['loss'])==set(expected) and np.isfinite(list(r['loss'].values())).all(),'Lost loss')
            if t in (1,100,300):
                q=r['probe'];b.check(set(q)==exp|{'conditional'} and all(np.isfinite(v) and v>0 for v in q.values()),'Gradient drift')
                probes[t]=q
        if r['event']=='trained':trained.append(r)
        if r['event'] in PARTS:eval_rows.append((r['event'],r['n']))
    fit_steps=[(t,min(t*30,11646)) for t in (1,*range(20,389,20),389)]
    b.check(seq==fit_steps[:len(seq)] and seq[-1][1]==n,'Incomplete fit chronology')
    report=dict(n=n,id=identity,probes=probes,trained=digest_state(w),exposure=expected,coverage=coverage,resumes=resumes,
                norms={k:float(v.norm()) for k,v in w.items()})
    if partial:return report
    done=b.read(root/'COMPLETE.json');digest=b.audit.sha(root/'pred.npz')
    b.check(n==11646 and set(probes)=={1,100,300} and len(trained)==1 and trained[0]['pairs']==expected and
            trained[0]['sha']==done['checkpoint']==b.audit.sha(root/'fit.pth') and report['trained']==done['trained'] and
            done['identity']==identity and done['sha']==rows[-1]['sha']==digest and rows[-1]['event']=='complete' and
            all(done[k]==v for k,v in dict(fit=11646,n=3124,cal=1312).items()) and not list(root.glob('*.part')) and
            not any(r['event']=='failed' for r in rows) and eval_rows==[(p,i) for p,end in zip(PARTS,[3124,1312])
            for i in (30,*range(600,end,600),end)],'Incomplete endpoint')
    report.update(sha=digest,checkpoint=done['checkpoint']);return report


def partition(data,part,m,e,ref,f,previous):
    y,g,tau,spec,v,en,dx,z,stats=prepare(data,part,m,e,ref,f);p=part+'_';n=len(y)
    for j in ('views','delta','names','energy'):np.testing.assert_array_equal(f[p+j],previous[p+j])
    for k in ACT+['static']:
        shift=f[p+k+'_shift'];b.check(shift.shape==(n,2,2),'Shift')
        if k!='static':
            a=f[p+k+'_change'];b.check(a.shape==shift.shape and a.dtype==np.uint8 and a.max()<=96,'Budget')
            stats[k]=dict(new_cells=float(a.mean()),changed=float((a>0).mean()),mean=float(shift.mean()),abs=float(abs(shift).mean()))
        key='action_only' if k=='orbit' else 'a_'+k
        z[key]=decode(shifted(v,en,shift),spec,dx)
    a=z['action_only'];np.testing.assert_allclose(a[:,2:4],f[p+'action'],atol=6.e-6,rtol=0)
    raw=b.dec.signed_readout(v[:,0],v[:,1],spec['edges'],spec['prior'],mode='mirror_only')[:,13:]
    pre=b.axis.read(v[:,0],v[:,1],spec)
    base=raw+z['original'][:,13:]-pre[:,13:]
    for k in EXP:
        change=f[p+k+'_update'];b.check(change.shape==(n,12) and np.isfinite(change).all() and abs(change).max()<=.5,'Unbounded update')
        corr=project(base,base+change,spec['edges'])-base
        key=k if k=='orbit' else 'r_'+k
        t=a.copy();t[:,13:]+=corr;z[key]=t
        mass=(np.logaddexp(0.,base+corr)-np.logaddexp(0.,base))@np.asarray(spec['edges'])[:,9:].T
        np.testing.assert_allclose(mass,0.,rtol=0,atol=2.e-12)
        stats['r_'+k]=dict(max_mass_error=float(abs(mass).max()),mean_abs=float(abs(corr).mean()))
    np.testing.assert_allclose(z['orbit'][:,13:],f[p+'reasons'],atol=6.e-6,rtol=0)
    out=comparison(z,y,g,tau,'orbit',stats);s=out['scores'];q=s['orbit'];o=s['original'];u,r=q['equal_tp']
    out['gates']=dict(baseline=stats['device_bits']==0,action=q['f1'][0]>o['f1'][0],reason=q['f1'][2]>o['f1'][2],
                volume=(u>=(8 if part=='outer' else 3) and r>=0),prefix=(part!='outer' or q['sign']['p']<.05),
                choice=all(u>s[k]['equal_tp'][0] for k in ('a_plain','a_opposite')),
                specificity=all(r>s[k]['equal_tp'][1] for k in ('r_local','r_opposite')))
    out['reason_gap']=explain_gap(y[:,4:],z['original'][:,4:],z['orbit'][:,4:],b.dec.logit(tau)[4:])
    out['paired_edits']=compare_edits(z,y,g,tau)
    out['allocation_gap']=explain_gap(y[:,4:],a[:,4:],z['orbit'][:,4:],b.dec.logit(tau)[4:])
    out['reason_controls']={}
    def quota(t):return (b.fixed_volume(t,z['original']>=b.dec.logit(tau))&y).astype(int)[:,4:]
    for k in ('action_only','r_local','r_opposite','r_within'):
        out['reason_controls'][k]=b.sign_test((quota(z['orbit'])-quota(z[k])).sum(1),g)
    return out


def verify(data,root,identity=ID):
    report=check_fit(data,root,False,identity);m,e,_=protocol(data,data/'ci29_ci33risk01')
    source=data/'ci33_pivot01/pred.npz';b.check(b.audit.sha(source)==PIVOT,'Unverified paired RGB')
    with np.load(data/'ci29_ci33risk01/pred.npz',allow_pickle=False) as ref,np.load(root/'pred.npz',allow_pickle=False) as f,np.load(source,allow_pickle=False) as prev:
        np.testing.assert_array_equal(f['states'],STATES)
        parts={k:partition(data,k,m,e,ref,f,prev) for k in PARTS}
    return dict(parts=parts,fit=report,primary='orbit',verifier=b.audit.sha(Path(__file__)),independent_test=False,
                eligible=all(all(s['gates'].values()) for s in parts.values()))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--partial',action='store_true');args=p.parse_args()
    if args.partial:print(check_fit(args.data,args.root,True))
    else:b.audit.save(args.root/'verified.json',verify(args.data,args.root))
