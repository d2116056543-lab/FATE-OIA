"""Pre-training test of a two-pole read and a genuine preserved-condition intervention."""
import argparse
import json
from pathlib import Path
import numpy as np
from ci33_ground_verify import load, read, audit, check, digest, dec, ap, auc, predict, paired, OWNER, SIGN
from ci33_path_audit import side, diagnose, pretest
from ci33_verify import score
from ci33_mir_cond import test_delta


ID='55fe955a2a43d18bd4f93eda9f83d09581c044a5f01f1f27ddada902f243a5fe'


def archive(data,root):
    ref=data/'ci33_ground01';m=read(root/'manifest.json');e=read(root/'COMPLETE.json')
    check(ID==m['identity']==e['identity']==digest({k:v for k,v in m.items() if k!='identity'}),'Identity')
    check(m['origin']==audit.sha(ref/'COMPLETE.json') and m['weight']==read(ref/'manifest.json')['weight'] and
          m['backbone']==read(data/'ci29_ci33fine01/manifest.json')['frozen'],'Weights')
    check(all(audit.sha(Path(__file__).with_name(k))==v for k,v in m['code'].items()),'Changed snapshot')
    log=[json.loads(row) for row in (root/'events.jsonl').read_bytes().splitlines()]
    check(log[0]['identity']==ID==log[-1]['identity'] and log[-1]['event']=='complete' and
          not list(root.glob('*.part')) and not list(root.glob('*.incoming')),'Incomplete')
    result=[]
    for part,n in [('cal',1312),('outer',3124)]:
        a=load(data,ref,part);path=root/(part+'.npz');rec=e['results'][part]
        check(rec['n']==n==len(a['y']) and rec['exact'] and audit.sha(path)==rec['sha'],'Digest')
        check([b['n'] for b in log if b['event']==part]==[5,*range(250,n,250),n],'Coverage')
        with np.load(path,allow_pickle=False) as f,np.load(ref/(part+'.npz'),allow_pickle=False) as orig:
            for k in ('names','y','views'):np.testing.assert_array_equal(f[k],orig[k])
            np.testing.assert_array_equal(f['names'],a['names'])
            x={k:f[k].astype(float) for k in f.files if k not in ('names','y','views')}
            check(all(np.isfinite(v).all() for v in x.values()),'Bad values')
            np.testing.assert_allclose(x['paths'][...,2:],orig['stats'][...,[10,9]],atol=2.e-6,rtol=1.e-5)
            np.testing.assert_allclose(x['paths'][...,:2].sum(-1),x['paths'][...,2:].sum(-1),atol=2.e-6,rtol=1.e-5)
        f={k:.75*v[:,0]+.25*v[:,1,::-1] for k,v in x.items() if k not in ('paths','probe')}
        u=x['paths'];f['path']=side(.75*u[:,0]+.25*u[:,1,dec.SIDE]);f['query']=f['path'][...,0]
        for k in ('inside','outside','fixed'):check((f[k][...,0]>=f[k][...,1]).all(),'Pole order')
        if part=='outer':
            check(x['probe'].shape==(3124,2,6),'Probes');f['probe']=x['probe']
        result.append((a,f))
    check(not set(result[0][0]['group'])&set(result[1][0]['group']),'Shared prefixes')
    return result


def describe(a,f,spec):
    b=a['live']>=dec.logit(a['tau']);truth=a['y'];action=truth[:,2:4];err=b[:,2:4]!=action
    real=side(truth[:,4:]);report=side(b[:,4:]);sup=real[:,:,:3].any(-1);rest=real[:,:,3:].any(-1)
    missing=~(real[:,:,3:]&report[:,:,3:]).any(-1);quiet=~(sup|rest)
    masks=dict(all=np.ones_like(err),silent=quiet,silent_wrong=quiet&err,silent_correct=quiet&~err,
        conflict_fn=sup&rest&action&err,restriction_fp=~sup&rest&~action&err&missing,
        support_fn=sup&action&err&~(real[:,:,:3]&(side(a['prob'])[:,:,:3]>.30)).any(-1))
    rows={}
    for name,m in masks.items():
        hi,lo=f['inside'][m].T;geom=f['geometry'][m]
        if not len(hi):rows[name]=dict(n=0);continue
        rows[name]=dict(n=int(m.sum()),opposite=float(((hi>0)&(lo<0)).mean()),gap=float((hi-lo).mean()),
                        c_norm=float(geom[:,0].mean()),h_c_abs_cos=float(abs(geom[:,1]).mean()),
                        projected_cos=float(geom[:,2].mean()),high=float(hi.mean()),low=float(lo.mean()))
    r=diagnose(a,spec,f['disc']);paths=f['path'];p=side(a['prob']);i=paths[...,0]-paths[...,2]
    rows['change']=dict(mean_interaction=float(abs(i).mean()),different_sign=float(((paths[...,0]*paths[...,2])<0).mean()),
                        mean_query=float(abs(paths[...,0]).mean()),mean_direct=float(abs(paths[...,3]).mean()))
    if 'probe' in f:
        rows['probe']={}
        for j,tag in enumerate(('raw','centered')):
            aps=[ap(truth[:,13+k],f['probe'][:,j,k]) if truth[:,13+k].any() else None for k in range(6)]
            rows['probe'][tag]=dict(ap=aps,mean=float(np.mean([x for x in aps if x is not None])))
    return dict(diagnosis=r,rows=rows,query=pretest(a,f['query']))


def design(a,f):
    z=a['live'][:,2:4];e=a['early'][:,2:4];p=side(a['prob']);sgn=SIGN[OWNER==2]
    b=np.dstack([z,e,f['disc'],p,np.broadcast_to([0.,1.],z.shape)])
    # No ground-truth labels or threshold-selected slices appear in the features.
    strength=f['query']*sgn
    return dict(base=b,inside=np.dstack((b,f['inside'])),outside=np.dstack((b,f['outside'])),
                wrong=np.dstack((b,f['outside'][:,::-1])),fixed=np.dstack((b,f['fixed'])),
                bulk=np.dstack((b,f['bulk'])),path=np.dstack((b,strength)),
                wrong_path=np.dstack((b,strength[:,::-1])))


def test(cal,outer):
    (a,x),(b,f)=cal,outer;train=design(a,x);ev=design(b,f);y=b['y'];g=b['group'];tau=b['tau'];z=b['live']
    t=y[:,2:4].ravel();groups=g.repeat(2);pred={};all_y=np.r_[a['y'][:,2:4].ravel(),t]
    tr=np.arange(len(all_y))<2*len(a['y']);check(not set(a['group'])&set(g),'Source contamination')
    for k,arr in train.items():
        X=np.concatenate([arr,ev[k]]).reshape(len(all_y),-1);pred[k]=predict(X,all_y,tr,~tr)
    truth=side(y[:,4:]);sup=truth[:,:,:3].any(-1);rest=truth[:,:,3:].any(-1);quiet=~(sup|rest)
    reported=side((z>=dec.logit(tau))[:,4:]);hit=(reported[:,:,3:]&truth[:,:,3:]).any(-1)
    trigger=(truth[:,:,:3]&(side(b['prob'])[:,:,:3]>.3)).any(-1);active=z[:,2:4]>=dec.logit(tau[2:4]);pos=y[:,2:4]
    masks=dict(all=np.ones_like(pos),silent=quiet,
               unreported_fp_vs_silent_tp=active&((~sup&rest&~hit&~pos)|(quiet&pos)),
               missed_fn_vs_restricted_tn=~active&((sup&~trigger&pos)|(~sup&rest&~pos)))
    slices={}
    for name,m in masks.items():
        m=m.ravel();yy=t[m];row=dict(n=len(yy),positive=int(yy.sum()),prefixes=len(set(groups[m])))
        if len(np.unique(yy))==2:
            row['auc']={k:auc(yy,p[m]) for k,p in pred.items()}
            row['gain']={k:v-row['auc']['base'] for k,v in row['auc'].items()}
            if name=='all' or row['gain']['outside']>=.01:
                row['paired']={k:paired(yy,groups[m],pred['outside'][m],pred[k][m]) for k in ('base','wrong','fixed')}
        slices[name]=row
    # Estimate only the conditional log-odds increment, not a new cut or intercept.
    alts={};before=z>=dec.logit(tau)
    for k,p in pred.items():
        r=z.copy();r[:,2:4]+=(dec.logit(p)-dec.logit(pred['base'])).reshape(-1,2);alts[k]=r
    table=score(z,alts,y,g,tau,2000);scoreboard={}
    for k,r in table['scores'].items():
        scoreboard[k]=dict(f1=r['f1'],fixed=r['corrected'][0],harm=r['harmed'][0],equal=r['per_label']['equal_tp'][2:4],
                           test=test_delta(y,alts[k],before,z,g),ci=r['delta_ci'][0])
    gate=all(slices[k]['gain']['outside']>=.01 for k in ('silent','unreported_fp_vs_silent_tp','missed_fn_vs_restricted_tn'))
    passed=gate and all(v['p_one_sided']<.05 for v in slices['all']['paired'].values()) and min(scoreboard['outside']['equal'])>0
    return dict(slices=slices,diagnostic=scoreboard,slice_gate=gate,passed=passed)


if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('--data',type=Path,required=True);data=arg.parse_args().data
    root=data/'ci33_polar01';cal,outer=archive(data,root);spec=read(data/'ci33_ground01/manifest.json')['spec']
    out=test(cal,outer);out.update(identity=ID,receipt=audit.sha(root/'COMPLETE.json'),code=audit.sha(Path(__file__)),
        cal=describe(*cal,spec),outer=describe(*outer,spec),scope='Fixed 1312 to 3124 prefix transfer, NOT full training; post-hoc label slices are never inputs.')
    for name,row in out['slices'].items():print('AUC',name,row.get('gain'))
    print('Diagnostics',out['diagnostic']);print('Reroute',out['outer']['query']);print('Screen',out['passed'])
    audit.save(root/'verified.json',out)
