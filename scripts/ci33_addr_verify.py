"""Independent, immutable audit of the paired address intervention; no development input."""
import argparse
import json
import random
from pathlib import Path
import numpy as np
from ci33_full_verify import check, read, digest, count, audit, cond, dec, axis, score
from ci33_witness_verify import archive
from ci33_mid_verify import ap
from ci33_reflection import views, ledger, fixed_volume
from ci33_mir_cond import test_delta


ARMS=['raw','swap','pair','drop','marginal','joint','residual','exchange']
CONTROLS=['raw','swap','pair','marginal','joint','residual','exchange','shuffle','reverse','constant']
RUN='ci29_ci33addr01'
ID='3024e30557422cdef3f447df3145b2637c642b3ffc935cdaaf560495b34beb1a'


def checked(data,root):
    m=read(root/'manifest.json');e=read(root/'COMPLETE.json');p=m['plan']
    check(m['identity']==e['identity']==ID==digest({k:v for k,v in m.items() if k!='identity'}),'Manifest changed')
    check(e['n']==3124 and e['exact'] and e['steps']==389 and p['heads']==ARMS and p['primary']=='drop' and
          p['controls']==CONTROLS and p['channels']==list(range(15,21)) and (p['top'],p['budget'],p['mirror'])==(48,96,.25)
          and not p['uses_development'] and not p['feature_cache'],'Unrecognized protocol')
    check(not list(root.glob('*.part')) and not list(root.glob('*.incoming')) and
          set(e['files'])=={'addr.pth','pred.npz'} and e['files']==read(root/'remote_hashes.json') and
          all(audit.sha(root/k)==v for k,v in e['files'].items()),'Damaged artifact')
    check(all(audit.sha(Path(__file__).parent/k)==v for k,v in m['source'].items()),'Trial source changed')
    log=[json.loads(line) for line in (root/'events.jsonl').read_bytes().splitlines()]
    log=[r for r in log if r['event']!='stdout_lost'];fit=[r for r in log if r['event']=='fit']
    check(log[0]['identity']==ID and log[-1]['event']=='complete' and log[-1]['sha']==e['files']['pred.npz'] and
          [r['step'] for r in fit]==[1,*range(25,389,25),389] and fit[-1]['n']==11646 and fit[-1]['pairs']==e['pairs']
          and min(e['pairs'])>0 and all(r['n']==min(r['step']*30,11646) and len(r['loss'])==8 and np.isfinite(r['loss']).all() for r in fit)
          and [r['n'] for r in log if r['event']=='rgb']==[30,600,1200,1800,2400,3000,3124],'Invalid journal')
    _,meta,y,g,names=cond.load(data,'outer');_,_,_,cg,cn=cond.load(data,'cal');tau=np.array(meta['tau'])
    par=data/'ci29_ci33fine01';pm,_,extra,_=archive(par,y,names,tau)
    check(m['parent']==pm['identity'] and m['weight']==read(par/'COMPLETE.json')['trained']['paired'] and
          m['public']==pm['frozen'] and m['splits']==pm['split'] and m['names']==digest(names.tolist()),'Parent changed')
    scan=read(data/'ci27_scan01/data.json');skip=set(names)|set(cn);ids=[i for i,n in enumerate(scan['names']) if n not in skip]
    prefix=lambda i:Path(scan['names'][i]).stem.split('_')[0]
    check(len(ids)==11646 and digest(ids)==m['splits'][0] and not set(g)&set(cg) and
          not set(map(prefix,ids))&(set(g)|set(cg)) and len(set(g))==1941,'Source overlap')
    random.Random(330721).shuffle(ids);check(digest(ids)==m['order'],'Training order')
    with np.load(root/'pred.npz',allow_pickle=False) as npz: rows={k:npz[k] for k in npz.files}
    for k,v in [('names',names),('y',y),('tau',tau),('views',np.stack([extra['paired_native'],extra['paired_flip']],1))]:
        np.testing.assert_array_equal(rows[k],v,err_msg=k)
    for k,v in rows.items():
        if k not in ('names','tau'):check(len(v)==3124 and np.isfinite(v).all(),'Invalid rows: '+k)
    check(rows['probe'].shape==(3124,2,8,6) and rows['role'].shape==(3124,2,2,8) and
          rows['geometry'].shape==(3124,2,4,5) and rows['field'].shape==(3124,2,25),'Wrong axes')
    for k in ['drop',*CONTROLS]:
        a=rows[k];check(a.shape==(3124,2,2,3) and a[...,1:].min()>=0 and a[...,1:].max()<=1.00001,k)
        np.testing.assert_allclose(a[...,2]*96,np.rint(a[...,2]*96),atol=1.e-5)
    spec=m['spec'];old=read(par/'joint_replay.json')['spec']
    for key in ('prior','reflect','tau','mirror','groups'):check(old[key]==spec[key],'Readout drift '+key)
    np.testing.assert_allclose(old['edges'],spec['edges'],rtol=1.e-6,atol=1.e-8)
    a,b,z,_=views(*rows['views'].transpose(1,0,2),spec);cut=dec.logit(tau)
    check(count(y,z>=cut)==[.7541112320177645,.7772775170035444,.5054743115460918,.6363841044692109],'Pilot score')
    return rows,spec,e,z,y,g,tau,(a>=cut)!=(b>=cut)


def conditional_ap(y,p):
    codes=y[:,:4]@(1<<np.arange(4));values=[];counts=[]
    for j in range(6):
        t=y[:,19+j];total=0.;n=0
        for a in np.unique(codes):
            subset=codes==a;k=int(t[subset].sum())
            if not 0<k<subset.sum():continue
            total+=ap(t[subset],p[subset,j])*k;n+=k
        values.append(total/max(1,n));counts.append(n)
    return dict(mean=float(np.mean(values)),by_channel=values,positives=counts)


def intervention(r,k,spec,z):
    v=r['views'].copy();v[:,:,2:4]=r[k] if k=='fixed_support' else r[k][...,0]
    # Rebuild the original signed decoder, then explicitly retain all protected scores.
    out=z.copy();out[:,2:4]=dec.signed_readout(v[:,0],v[:,1],spec['edges'],spec['prior'])[:,2:4]
    return out


def audit_trial(data,root):
    r,spec,e,z,y,g,tau,dis=checked(data,root);cut=dec.logit(tau);b=z>=cut
    alts={k:intervention(r,k,spec,z) for k in ['drop',*CONTROLS,'fixed_support']}
    res=score(z,alts,y,g,tau);summary={};probes={}
    for i,k in enumerate(ARMS):
        a=r['probe'][:,:,i].astype(float)
        probes[k]=conditional_ap(y,.75*a[:,0]+.25*a[:,1][:,[3,4,5,0,1,2]])
    for k,q in alts.items():
        diag=res['scores'][k];protected=np.r_[0:2,4:25]
        np.testing.assert_array_equal(z[:,protected],q[:,protected]);np.testing.assert_array_equal(count(y,q>=cut),diag['f1'])
        if k!='fixed_support':check(all(e['scores'][k][v]==diag[v] for v in ('corrected','harmed','equal_tp','f1')),'Failed recount: '+k)
        eq=fixed_volume(q,b);gain=(eq&y).sum(0)-(b&y).sum(0);p=q>=cut
        np.testing.assert_array_equal(gain,diag['per_label']['equal_tp'])
        ledger0=ledger(q,z,y,cut,dis);delta=q[:,2:4]-z[:,2:4]
        row=dict(f1=diag['f1'],ci=diag['delta_ci'][0],fixed=diag['corrected'][0],harm=diag['harmed'][0],
                 equal=gain[2:4].tolist(),rate=(p.sum(0)-b.sum(0))[2:4].tolist(),shift=delta.mean(0).tolist(),
                 rank=diag['decomposition']['rank'][0],volume=diag['decomposition']['rate'][0],
                 agree_net=ledger0['agree']['net']['action'],split_net=ledger0['split']['net']['action'],
                 rms=float(np.sqrt(np.mean(delta**2))),abs_95=float(np.percentile(abs(delta),95)))
        if k!='fixed_support':row.update(tv=float(r[k][...,1].mean()),replaced=float(96*(1-r[k][...,2]).mean()))
        summary[k]=row;print(k,round(row['f1'][0],7),row['fixed'],row['harm'],row['equal'],row['rate'],row.get('replaced'))
    comparisons={k:test_delta(y,alts['drop'],b,q,g) for k,q in dict(original=z,**alts).items() if k!='drop'}
    primary=summary['drop'];fix=primary['fixed'];total=fix+primary['harm'];rho=r['drop'][...,1]
    tv=.75*rho[:,0]+.25*rho[:,1,::-1];flag=tv>=np.quantile(tv,.8);ok=(b==y)[:,2:4];ok2=(alts['drop']>=cut)==y
    gain=ok2[:,2:4].astype(int)-ok.astype(int);high=int(gain[flag].sum());low=int(gain[~flag].sum())
    controls=['raw','swap','shuffle','exchange','reverse']
    gates=dict(ap=probes['drop']['mean']>=.48,novel=float(r['overlap'].mean())<.85,
               positive=primary['f1'][0]>res['baseline']['f1'][0] and primary['f1'][2]>=res['baseline']['f1'][2],
               rank=sum(primary['equal'])>=6 and min(primary['equal'])>0,
               paired=all(comparisons[k]['tp']>=4 and comparisons[k]['p']<.05 for k in controls),
               rate=max(map(abs,primary['rate']))/len(y)<=.001,precision=fix/max(total,1)>=.58,
               intervention=high>0 and primary['agree_net']>=0)
    out=dict(identity=ID,n=len(y),sources=len(set(g)),baseline=res['baseline']['f1'],summary=summary,
             ap=probes,overlap=float(r['overlap'].mean()),value_shift=float(r['value_shift'].mean()),
             shift_magnitude=float(r['magnitude'].mean()),high_tv_net=high,other_tv_net=low,paired=comparisons,
             pairs=e['pairs'],gates=gates,eligible=all(gates.values()),test=False,verifier=audit.sha(Path(__file__)),
             pred=e['files']['pred.npz'],metadata=audit.sha(root/'manifest.json'))
    print('AP', {k:round(a['mean'],5) for k,a in probes.items()},'gates',gates)
    audit.save(root/'verified.json',out)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--data',type=Path,required=True);d=a.parse_args().data
    audit_trial(d,d/RUN)
