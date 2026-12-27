"""Rebuild the test-selected checkpoint's lateral readout from saved scalar moments."""
import argparse
import json
from pathlib import Path
import numpy as np
from ci33_bpe_replication import source,RECEIPT,b
from ci33_full_verify import check_inputs,RUN


ID='8fa591e1b727f2410dd1e9c794873bee9057f5784ff7414b943273c109e011c2'


def restore(x,c,params):
    b.check(x.shape==c.shape and x.shape[1:]==(12,4) and all(np.isfinite(a).all() and a[:,:,1:].min()>=-1.e-8
            for a in (x,c)),'Invalid scalar moments')
    def gap(u):
        v=np.zeros_like(u);v[:,:,1]=u[:,:,1];v[:,:,3]=u[:,:,2];return v
    def read(k,a):
        w=np.asarray(params[k]['coef'])[13:];u=np.asarray(params[k]['mean'])[13:]
        b.check(w.shape==u.shape==a.shape[1:] and np.array_equal(w,w[b.dec.PI[13:]-13]),'Coefficient identity')
        return np.einsum('ijk,jk->ij',a-u,w)
    main=read('bipolar',gap(x))
    return dict(side_reason=main,variance=read('variance',x[:,:,[0,3]]),outside=read('outside',gap(c)),
                wrong_side=main[:,b.dec.PI[13:]-13],mean=read('mean',x[:,:,:1]))


def verify(data,root):
    m,done=[b.read(root/k) for k in ('manifest.json','COMPLETE.json')]
    ref=data/RUN;parent,y,g,names,*_=check_inputs(data,ref);_,params=source(data);spec=m['spec']
    old=data/'ci33_jec_reference01';head=b.read(ref/'COMPLETE.json')['best']
    b.check(ID==done['identity']==m['identity']==b.digest({k:v for k,v in m.items() if k!='identity'}) and
            m['ref']==b.audit.sha(old/'outputs.npz')==b.read(old/'COMPLETE.json')['sha'] and m['fit_receipt']==RECEIPT
            and m['weights']==head['weights'] and head['epoch']==12 and head['checkpoint']==b.audit.sha(ref/'epoch_12.pth')
            and m['backbone']==parent['public'] and spec==b.read(old/'manifest.json')['spec'] and spec['tau']==parent['tau']
            and all(b.audit.sha(Path(__file__).with_name(k))==v for k,v in m['code'].items()),'Protocol')
    rows=[json.loads(s) for s in (root/'events.jsonl').read_bytes().splitlines()]
    b.check([(r['event'],r.get('n')) for r in rows]==[('init',None)]+[('rgb',i) for i in [5,*range(500,4572,500),4572]]+
            [('complete',None)] and rows[0]['identity']==rows[-1]['identity']==ID and done['n']==len(y)==4572
            and done['sha']==b.audit.sha(root/'pred.npz') and not list(root.glob('*.part')),'Incomplete collection')
    with np.load(root/'pred.npz',allow_pickle=False) as a,np.load(old/'outputs.npz',allow_pickle=False) as d:
        np.testing.assert_array_equal(a['names'],names);v=a['views'];np.testing.assert_array_equal(d['live'],v)
        fixes=restore(a['inside'],a['outside'],params);np.testing.assert_allclose(a['delta'],fixes['side_reason'],rtol=0,atol=1.e-12)
    base=b.axis.read(v[:,0],v[:,1],spec);tau=np.asarray(spec['tau']);cut=b.dec.logit(tau);before=base>=cut
    with np.load(ref/'epoch_12.npz',allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['names'],names);np.testing.assert_array_equal(before,saved['pred'])
        np.testing.assert_array_equal(saved['y'],y)
    b.check(b.count(y,before)[::2]==[.7581523267660536,.4984495909995304],'Baseline drift')
    z={'live':base};ledger={};quota={}
    for k,x in fixes.items():
        d=np.zeros_like(base);d[:,13:]=x;z[k]=b.apply(v,spec,d)
        np.testing.assert_array_equal(z[k][:,np.r_[0:2,4:13]],base[:,np.r_[0:2,4:13]])
        # Edges propagate only to the matching action. No second pass back into the visual readout.
        a=b.dec.signed_readout(v[:,0],v[:,1],spec['edges'],spec['prior'],mode='mirror_only')
        u=v.astype(float);u[:,0]+=np.clip(d,-1.5,1.5);u[:,1]+=np.clip(d[:,b.dec.PI],-1.5,1.5)
        f=b.dec.signed_readout(u[:,0],u[:,1],spec['edges'],spec['prior'],mode='mirror_only')
        np.testing.assert_allclose(z[k][:,13:]-base[:,13:],f[:,13:]-a[:,13:],rtol=0,atol=1.e-12)
        np.testing.assert_allclose(z[k][:,:4]-base[:,:4],(np.logaddexp(0,f[:,4:])-np.logaddexp(0,a[:,4:]))@
                                   np.asarray(spec['edges']).T,rtol=0,atol=1.e-12)
    report=b.score(base,z,y,g,tau,4000)
    for k,t in z.items():
        s=report['scores'][k];change=(t>=cut)!=before;quota[k]=(b.fixed_volume(t,before)&y).astype(int)
        gain=(quota[k]-quota['live']).sum(0);fix=change&(before!=y);harm=change&(before==y)
        b.check(s['equal_tp']==[int(gain[:4].sum()),int(gain[4:].sum())],'Quota')
        ledger[k]=dict(by_label=gain.tolist(),fix=fix.sum(0).tolist(),harm=harm.sum(0).tolist(),
                       mean_abs=np.abs(t-base).mean(0).tolist(),side_ap=float(np.mean([b.ap(y[:,j],t[:,j]) for j in range(13,25)])))
        print(k,s['f1'][::2],s['equal_tp'],s['corrected'],s['harmed'],flush=True)
    tests={k:b.sign_test((quota['side_reason']-v)[:,13:].sum(1),g) for k,v in quota.items() if k!='side_reason'}
    s=report['scores']['side_reason'];a,r=s['f1'][::2];p,q=report['baseline']['f1'][::2]
    report.update(identity=ID,ledger=ledger,contrasts=tests,plan=m['plan'],n=len(y),prefixes=len(set(g)),
                  prediction_sha=done['sha'],verifier=b.audit.sha(Path(__file__)),independent_test=False,
                  eligible=bool(a>=p and r>q and s['equal_tp'][1]>0),target=bool(a>=.76 and r>=.4849884497108696))
    return report


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);ap.add_argument('--root',type=Path,required=True)
    a=ap.parse_args();b.audit.save(a.root/'verified.json',verify(a.data,a.root))
