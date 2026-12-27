"""Disentangle longitudinal count from choice in a single conditional energy model."""
import argparse
import json
from pathlib import Path
import numpy as np
from ci33_risk_verify import b,offset,protocol,tally

PRIMARY='count_conditional'
PLAN=dict(primary=PRIMARY,uses_test=False,fit=False,mirror=.25,actions='preserve live side marginal',
          controls=['static_front','choice_static','count_unlocked'],
          gate='Both splits: higher action macro; matched action TP >= 6/3, no reason macro or matched TP loss; '
               'no lateral bit changes; positive gain vs static_front; no net harm in 00/11; outer p < .05.')


def partition_energy(live,shift,states):
    np.testing.assert_array_equal(states,np.array([[i>>j&1 for j in range(4)] for i in range(16)]))
    b.check(live.shape[:-1]==shift.shape[:-1] and live.shape[-1]==16 and shift.shape[-1]==4,'State dimensions')
    x=live.astype(float).reshape(-1,4,4);s=x+(shift[...,:2].astype(float)@states[:4,:2].T).reshape(-1,1,4)
    def mass(u):return np.logaddexp.reduce(u,-1,keepdims=True)
    def choice(source,conditional):
        # Inside each fixed lateral assignment the groups are 00, {10,01}, 11.
        out=source.copy();a=source[:,:,1:3];v=conditional[:,:,1:3]
        out[:,:,1:3]=v-mass(v)+mass(a);return out
    selected=choice(s,x);locked=selected-mass(selected)+mass(x);reverse=choice(x,s)
    for u in (locked,reverse):np.testing.assert_allclose(mass(u),mass(x),atol=1.e-12,rtol=0)
    np.testing.assert_allclose(locked[:,:,1]-locked[:,:,2],x[:,:,1]-x[:,:,2],atol=1.e-12,rtol=0)
    np.testing.assert_allclose(mass(locked[:,:,1:3])-mass(locked),mass(s[:,:,1:3])-mass(s),atol=1.e-12,rtol=0)
    return {k:q.reshape(live.shape) for k,q in [('static_front',s),('choice_static',reverse),('count_unlocked',selected),(PRIMARY,locked)]}


def effective_shift(live,shift,states,target):
    # The GPU rounds the two endpoint GEMMs separately. Fit only their four unary
    # coordinates to the stored model marginals, without labels or cutoffs.
    e=live.reshape(-1,16);s=shift.reshape(-1,4).astype(float);t=target.reshape(-1,4).astype(float)
    discrepancy=float(abs(b.dec.marginal(e+s@states.T,states)-t).max())
    prob=b.dec.sigmoid(t)
    for _ in range(5):
        u=e+s@states.T;p=np.exp(u-np.logaddexp.reduce(u,1,keepdims=True));mu=p@states
        cov=(p[:,None,:]*states.T)@states-mu[:,:,None]*mu[:,None,:]
        s+=np.linalg.solve(cov,(prob-mu)[...,None])[...,0]
    np.testing.assert_allclose(b.dec.marginal(e+s@states.T,states),t,rtol=0,atol=1.e-9)
    return s.reshape(shift.shape),discrepancy


def calc(data,root,part):
    r=data/'ci29_ci33risk01';m,e,_=protocol(data,r);n=3124 if part=='outer' else 1312
    _,meta,y,g,names=b.cond.load(data,part);p=part+'_';cut=b.dec.logit(m['tau']);tau=np.asarray(m['tau'])
    cf=data/'ci29_ci33cfs01';check=b.check
    check(b.audit.sha(cf/'pred.npz')==b.read(cf/'verified.json')['sha']==
          '7d3a098e32ab2aa91bcc249b52d3e712245fc16181a3f934ba52d75bcba69f04','CFS inputs')
    src=data/'ci29_ci33pils01' if part=='outer' else root
    done=b.read(src/'COMPLETE.json');sha=b.audit.sha(src/'pred.npz')
    if part=='outer':check(sha==done['files']['pred.npz'],'PILS predictions')
    else:
        cfg=b.read(root/'manifest.json');logs=[json.loads(t) for t in (root/'events.jsonl').read_bytes().splitlines()]
        check(cfg['weight']==e['trained']['original'] and cfg['batch']==30 and cfg['code']==b.audit.sha(Path(__file__).with_name('ci33_count_native.py')) and
              cfg['source']==b.audit.sha(cf/'pred.npz') and done['manifest']==b.audit.sha(root/'manifest.json') and
              done['sha']==sha and done['n']==n and not cfg['uses_test'] and not cfg['cache'] and
              [(u['event'],u.get('n')) for u in logs]==[('init',None)]+[('rgb',i) for i in (30,300,600,900,1200,1312)]+[('complete',None)] and
              logs[-1]['sha']==sha and not list(root.glob('*.part')),'Local replay')
    with np.load(r/'pred.npz',allow_pickle=False) as a,np.load(cf/'pred.npz',allow_pickle=False) as c,np.load(src/'pred.npz',allow_pickle=False) as f:
        for ref in (a[p+'names'],c[p+'names'],f['names']):np.testing.assert_array_equal(names,ref)
        k='original_' if part=='outer' else '';states=f['states'].astype(float);live=f[k+'energy'].astype(float);v=f[k+'views']
        np.testing.assert_array_equal(c[p+'views'],a[p+'original_views']);source_views=c[p+'views']
        np.testing.assert_array_equal(meta['tau'],tau);np.testing.assert_array_equal(a[p+'y'],y)
        shift=c[p+'static_shift'];edges=a['original_edges'];dx=a[p+'original_delta'];source_dx=dx;static=c[p+'static']
        same_views=bool(np.array_equal(source_views,v));source_error=float(abs(v-source_views).max())
        if part=='outer':check(same_views,'Outer energy mismatch')
        else:
            check(done['exact']==same_views and done['max_abs']==source_error,'Cross-device receipt')
            shift=f['shift'];static=f['static'];dx=f['delta']
            mu,w=[np.asarray(m['pars'][j])[13:,1::2] for j in ('mean','coef')]
            np.testing.assert_allclose(dx,((f['moments']-mu)*w).sum(2).clip(-1.5,1.5),atol=2.e-12,rtol=0)
            if same_views:
                np.testing.assert_array_equal(static,c[p+'static']);np.testing.assert_array_equal(shift,c[p+'static_shift'])
                np.testing.assert_array_equal(dx,source_dx)
        def marginal(x):return b.dec.marginal(x.reshape(-1,16),states).reshape(n,2,4)
        np.testing.assert_allclose(marginal(live),v[:,:,:4],rtol=0,atol=1.e-5)
        actual,discrepancy=effective_shift(live,shift,states,static)
    spec=dict(edges=edges,prior=m['prior'],tau=tau,groups=m['groups'],mirror=.25,reflect=b.dec.PI)
    def read(x,d=dx):
        z=b.axis.read(x[:,0],x[:,1],spec);z[:,13:]+=offset(x,spec,d);return z
    base=read(v);old=base>=cut;original=read(source_views,source_dx)
    check(b.count(y,original>=cut)==e['scores'][part]['original'],'Baseline score')
    z={'original':base};m0=marginal(live)
    for k,en in partition_energy(live,shift,states).items():
        t=v.astype(float);diff=marginal(en)-m0
        if k in (PRIMARY,'choice_static'):
            np.testing.assert_allclose(diff[:,:,2:],0.,atol=1.e-12,rtol=0);diff[:,:,2:]=0.
        t[:,:,:4]+=diff;z[k]=read(t)
    alt=partition_energy(live,actual,states)[PRIMARY];tv=v.astype(float);tv[:,:,:2]+=(marginal(alt)-m0)[:,:,:2]
    sensitivity=read(tv);bits=sensitivity>=cut;ref=z[PRIMARY]>=cut
    result=b.score(base,z,y,g,tau,4000);eq=(y[:,0]==y[:,1]);mask=np.broadcast_to(eq[:,None],(n,2))
    result['precision']=dict(gemm_discrepancy=discrepancy,reconciled=b.count(y,bits),changes=int((bits!=ref).sum()),
                             source_views_exact=same_views,source_max_abs=source_error,source_bits_changed=int((old!=(original>=cut)).sum()),
                             max_shift=float(abs(actual-shift).max()),quota_changes=int((b.fixed_volume(sensitivity,old)!=b.fixed_volume(z[PRIMARY],old)).sum()))
    for k,t in z.items():
        new=t>=cut;d=(b.fixed_volume(t,old)&y).astype(int)-(old&y).astype(int);s=result['scores'][k]
        s.update(each=d.sum(0).tolist(),sign=b.sign_test(d[:,:4].sum(1),g),equal_state=tally(y[:,:2],old[:,:2],new[:,:2],mask),
                 unequal=tally(y[:,:2],old[:,:2],new[:,:2],~mask),lateral_change=int((old[:,2:4]!=new[:,2:4]).sum()))
        print(part,k,s['f1'][::2],s['equal_tp'],s['each'][:4],s['corrected'],s['harmed'],s['equal_state']['net'])
    q=result['scores'][PRIMARY];ref=result['scores']['original'];outer=part=='outer'
    result['gates']=dict(action=q['f1'][0]>ref['f1'][0],reason=q['f1'][2]>=ref['f1'][2] and q['equal_tp'][1]>=0,
                         quota=q['equal_tp'][0]>=(6 if outer else 3),side=q['lateral_change']==0,safety=q['equal_state']['net']>=0,
                         specificity=q['equal_tp'][0]>result['scores']['static_front']['equal_tp'][0],prefix=not outer or q['sign']['p']<.05)
    result['sha']=sha;return result


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);ap.add_argument('--root',type=Path,required=True)
    a=ap.parse_args();out={p:calc(a.data,a.root,p) for p in ('outer','cal')}
    b.audit.save(a.root/'verified.json',dict(parts=out,plan=PLAN,verifier=b.audit.sha(Path(__file__)),
                 eligible=all(all(u['gates'].values()) for u in out.values()),independent_test=False))
