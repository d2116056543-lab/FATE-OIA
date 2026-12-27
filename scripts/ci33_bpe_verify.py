"""Reconstruct the within-address log-moment screen from detached scalar outputs."""
import argparse
import json
from pathlib import Path

import numpy as np
from ci33_ctv_verify import neutral,OWNER
from ci33_jec_verify import cond,dec,axis,audit,read,check,count,ap,score,digest,fixed_volume
from ci33_source_overlap import sign_test


ID='be6e0f0eb64895dcfb32dd5627ab27d96bfc9a5c6932cfed12abe48248de1598'
ARMS=['bipolar','mean','variance','upper','outside','margin']
RARE=[9,10,*range(12,19)]


def validate(data,root):
    m,e=[read(root/f) for f in ['manifest.json','COMPLETE.json']]
    parent=read(data/'ci29_ci33fine01'/'COMPLETE.json')
    check(m['identity']==e['identity']==ID==digest({k:v for k,v in m.items() if k!='identity'}) and
          m['weight']==parent['trained']['paired'] and m['parent']==parent['identity'] and
          m['public']==read(data/'ci29_ci33fine01/manifest.json')['frozen'] and e['n']==3124 and e['exact'] and
          m['plan']['arms']==ARMS and not m['plan']['cache'] and not m['plan']['test'] and
          all(audit.sha(Path(__file__).with_name(k))==v for k,v in m['source'].items()),'Protocol')
    check(audit.sha(root/'pred.npz')==e['files']['pred.npz'] and not list(root.glob('*.part'))
          and not list(root.glob('*.incoming')),'Archive')
    if (root/'last.pth').exists():check(audit.sha(root/'last.pth')==e['checkpoint'],'Checkpoint')
    else:check(read(root/'remote_hashes.json')['last.pth']==e['checkpoint'],'Remote checkpoint')
    rows=[json.loads(s) for s in (root/'events.jsonl').read_bytes().splitlines() if b'stdout_lost' not in s]
    seq=[('init',None)]+[('fit',i) for i in [30,*range(1500,11646,1500),11646]]+[('frozen',11646)]
    seq+=[('outer',n) for n in [30,1500,3000,3124]]+[('complete',None)]
    check([(r['event'],r.get('n')) for r in rows]==seq and rows[0]['identity']==rows[-1]['identity']==ID and
          rows[-1]['sha']==e['files']['pred.npz'] and rows[-6]['checkpoint']==e['checkpoint'],'Incomplete log')
    return m['spec'],e['params']


def reconstruct(inside,outside,z,params):
    values={}
    for key,x in [('bipolar',inside),('outside',outside)]:
        mu,p,n,v=np.moveaxis(x,-1,0)
        check(np.isfinite(x).all() and min(p.min(),n.min(),v.min())>=-1.e-8,'Invalid moments')
        f=np.stack([mu+p,p,n-mu,n],2);f[:,4:,::2]=0;values[key]=f
        if key=='bipolar':
            values['mean']=mu[:,:,None];values['upper']=np.stack([mu+p,p],2)
            values['variance']=np.stack([mu,v],2);values['margin']=z[:,:,None]
    result=[]
    for k in ARMS:
        w=np.asarray(params[k]['coef']);mu=np.asarray(params[k]['mean'])
        check(w.shape==mu.shape==values[k].shape[1:] and np.array_equal(w,w[dec.PI]) and
              np.array_equal(mu,mu[dec.PI]) and np.isfinite(w).all(),'Mirror tying')
        result.append(np.einsum('njp,jp->njp',values[k]-mu,w).sum(-1))
    return np.stack(result,1)


def apply(views,spec,delta):
    v=views.astype(float);u=delta.clip(-1.5,1.5)
    v[:,0]+=u;v[:,1]+=u[:,dec.PI]
    return axis.read(v[:,0],v[:,1],spec)


def subgroups(y,b,t):
    s=y[:,13:19].reshape(-1,2,3).any(-1);r=y[:,19:].reshape(-1,2,3).any(-1)
    report=np.stack([y[:,4:][:,OWNER==j].any(1) for j in range(4)],1)
    out={}
    for key,sl,m in [('front_silent',slice(2),~report[:,:2]),('side_silent',slice(2,4),~(s|r)),
                     ('mixed',slice(2,4),s&r),('restriction',slice(2,4),~s&r),('support',slice(2,4),s&~r)]:
        a=y[:,sl];old=b[:,sl];new=t[:,sl];diff=old!=new
        fix=diff&m&(new==a);harm=diff&m&(old==a)
        out[key]=dict(n=int(m.sum()),fix=int(fix.sum()),harm=int(harm.sum()),net=int(fix.sum()-harm.sum()),
                      fp_net=int((fix&~a).sum()-(harm&~a).sum()),fn_net=int((fix&a).sum()-(harm&a).sum()))
    return out


def verify(data,root):
    spec,params=validate(data,root)
    _,meta,y,g,names=cond.load(data,'outer');tau=np.asarray(meta['tau']);cut=dec.logit(tau)
    np.testing.assert_array_equal(tau,spec['tau'])
    with np.load(root/'pred.npz',allow_pickle=False) as d,np.load(data/'ci29_ci33fine01/pred.npz',allow_pickle=False) as parent:
        for k,ref in [('names',names),('y',y)]:np.testing.assert_array_equal(d[k],ref)
        v=d['views'];coarse=d['coarse'].astype(float);inside=d['moments'].astype(float);outside=d['control'].astype(float)
        np.testing.assert_array_equal(v,np.stack([parent['paired_native'],parent['paired_flip']],1))
        base=axis.read(v[:,0],v[:,1],spec);b=base>=cut
        check(count(y,b)[::2]==[.7541112320177645,.5054743115460918] and len(set(g))==1941,'Anchor')
        restored=reconstruct(inside,outside,base,params);delta=d['delta'].astype(float)
        check(delta.shape==(3124,6,25) and np.isfinite(delta).all(),'Delta')
        np.testing.assert_allclose(delta,restored,atol=2.e-5,rtol=2.e-5)
        err=float(abs(delta-restored).max())
    raw=delta[:,0];coarse=.75*coarse[:,0,:4]+.25*coarse[:,1,dec.PI[:4]]
    # Move all scalar corrections of one owner together, to preserve within-group dependence.
    proj=np.zeros((len(y),4,7));proj[:,:,0]=raw[:,:4]
    for j in range(4):
        columns=raw[:,4:][:,OWNER==j];proj[:,j,1:1+columns.shape[1]]=columns
    ids,cos=neutral(coarse,proj,g,seed=334093)
    control=raw[ids[:,np.r_[0:4,OWNER]],np.arange(25)]
    np.testing.assert_array_equal(np.sort(control,0),np.sort(raw,0))
    z={'live':base,**{k:apply(v,spec,delta[:,i]) for i,k in enumerate(ARMS)},'neutral':apply(v,spec,control)}
    for k,s in [('action_only',slice(4)),('reason_only',slice(4,25))]:
        d=np.zeros_like(raw);d[:,s]=raw[:,s];z[k]=apply(v,spec,d)
    report=score(base,z,y,g,tau,4000);ledger={};tp={};tests={}
    for k,vals in z.items():
        t=vals>=cut;tp[k]=(fixed_volume(vals,b)&y).astype(int);gain=(tp[k]-tp['live']).sum(0)
        row=report['scores'][k];l=ledger[k]=subgroups(y,b,t)
        check(row['equal_tp']==[int(gain[:4].sum()),int(gain[4:].sum())],'Quota')
        l.update(by_label=gain.tolist(),rate=float(t[:,:4].mean()-b[:,:4].mean()),
                 rare=float(np.mean([ap(y[:,j],vals[:,j]) for j in RARE])))
        print(k,row['f1'][::2],row['equal_tp'],l['side_silent']['net'],flush=True)
    for k,x in tp.items():
        if k!='bipolar':tests[k]=sign_test((tp['bipolar']-x)[:,:4].sum(1),g)
    s=report['scores']['bipolar'];m=ledger['bipolar']
    gates=dict(increase=all(s['f1'][j]>report['baseline']['f1'][j] for j in [0,2]),
               quota=s['equal_tp'][0]>=8 and s['equal_tp'][1]>=2,
               paired=all(tests[k]['tp']>=5 and tests[k]['p']<.05 for k in ['mean','variance','outside','neutral']),
               mixed=m['mixed']['fn_net']>=3,side=m['side_silent']['net']>=0,front=m['front_silent']['fp_net']>=3,
               rare=m['rare']>=ledger['live']['rare'],rate=abs(m['rate'])<=.0015)
    report.update(identity=ID,n=len(y),prefixes=len(set(g)),ledger=ledger,contrasts=tests,control=cos,
                  replay_max_abs=err,independent_test=False,gates=gates,eligible=all(gates.values()),
                  receipt=audit.sha(root/'COMPLETE.json'),verifier=audit.sha(Path(__file__)),
                  moments={k:dict(action=x[:,:4].mean((0,1)).tolist(),reason=x[:,4:].mean((0,1)).tolist(),
                            gap_corr=[float(np.corrcoef(t[:,:,1].ravel(),t[:,:,2].ravel())[0,1]) for t in [x[:,:4],x[:,4:]]])
                           for k,x in [('inside',inside),('outside',outside)]},
                  scope='Single frozen head, log-moment probe only. Delta observed as float32 and reconstructed '
                        'from rounded statistics. Action and reason messages replayed, no new addressing or full training.')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--root',type=Path,required=True)
    a=p.parse_args();audit.save(a.root/'verified.json',verify(a.data,a.root))
