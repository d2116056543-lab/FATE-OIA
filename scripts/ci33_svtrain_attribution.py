"""Paired diagnostic hybrids only. No prediction from these factorizations is deployable."""
import argparse
import itertools
import math
from pathlib import Path

import numpy as np
from ci33_svtrain_verify import ID,ARMS,dec,read,digest,audit,check,cond,controls,fixed_volume,count,axis
from ci33_ctv_verify import effects
from ci33_lift_verify import archive
from ci33_certificate import calibrate,target,features,posterior,project,events


def stats(y,z,cut,b):
    pred=z>=cut;hit=(pred&y).sum(0);den=y.sum(0)+pred.sum(0)
    f1=2*hit/np.maximum(1,den);quota=((fixed_volume(z,b)&y).astype(int)-(b&y).astype(int)).sum(0)
    scores=count(y,pred)
    np.testing.assert_allclose(scores[::2],[f1[:4].mean(),f1[4:].mean()],atol=1.e-13,rtol=0)
    return dict(f1=scores,each=f1.tolist(),tp=hit.tolist(),fp=(pred&~y).sum(0).tolist(),by_label=quota.tolist(),
                equal_tp=[int(quota[:4].sum()),int(quota[4:].sum())],
                flip=[int(((pred!=b)&(pred==y)).sum()),int(((pred!=b)&(b==y)).sum())])


def shapley(rows):
    out={}
    for field in ['each','f1','by_label','equal_tp']:
        v={k:np.asarray(d[field],float) for k,d in rows.items()};a=np.zeros((3,len(v['000'])))
        for j in range(3):
            for k in v:
                if k[j]=='1':continue
                alt=k[:j]+'1'+k[j+1:];n=k.count('1')
                a[j]+=(v[alt]-v[k])/(3*math.comb(2,n))
        np.testing.assert_allclose(a.sum(0),v['111']-v['000'],atol=1.e-12,rtol=0)
        out[field]=dict(zip(['actions','reasons','edges'],a.tolist()))
    return out


def factor(v,w,spec,y,cut,b):
    rows={}
    for i,j,k in itertools.product([0,1],repeat=3):
        u=np.concatenate((v[i][:,:,:4],v[j][:,:,4:]),2)
        z=axis.read(u[:,0],u[:,1],dict(spec,edges=w[k].tolist()))
        rows[str(i)+str(j)+str(k)]=stats(y,z,cut,b)
    return dict(cells=rows,contribution=shapley(rows))


def scope(data):
    c,o=[archive(data,data/'ci33_lift01',name) for name in ['cal','outer']]
    fit=calibrate(features(c['views']['live']),target(c['y']))
    v=o['views']['live'];p=posterior(features(v),fit);y=o['y'];cut=dec.logit(o['tau'])
    base=o['live'];b=base>=cut;z=project(v,o['spec'],p,'interval')
    ref=read(data/'ci33_certificate.json')
    check(ref['probabilities']==digest(p.tolist()) and ref['scores']['interval']['f1']==count(y,z>=cut),'Certificate')
    a,s,r=events(y);bits=z>=cut;delta=z[:,2:4]-base[:,2:4]
    out={}
    for k,mask in [('all',np.ones_like(a)),('reported',s|r),('keep_only_corrections',(bits[:,2:4]==a)&(b[:,2:4]!=a)),
                   ('protect_silent_errors',(s|r)|(b[:,2:4]!=a))]:
        d=delta*mask;t=v.astype(float);t[:,0,2:4]+=d;t[:,1,2:4]+=d[:,::-1]
        q=axis.read(t[:,0],t[:,1],o['spec'])
        np.testing.assert_array_equal(q[:,2:4]>=cut[2:4],np.where(mask,bits[:,2:4],b[:,2:4]))
        out[k]=stats(y,q,cut,b)
    return dict(rows=out,baseline=count(y,b),
                caveat='Reported and oracle rows use truth, are not predictions, and cannot enter development. '
                       'Keeping only actual corrections bounds fixed-bit action F1 for any on/off selector on these two outputs.')


def run(data):
    root=data/'ci29_ci33svtrain01';m,end,verified=[read(root/k) for k in ('manifest.json','COMPLETE.json','remote_verified.json')]
    check(m['identity']==end['identity']==verified['identity']==ID==digest({k:v for k,v in m.items() if k!='identity'}) and
          verified['receipt']==audit.sha(root/'COMPLETE.json') and not list(root.glob('*.part')) and
          audit.sha(root/'pred.npz')==end['files']['pred.npz'],'Archive')
    _,meta,y,g,names=cond.load(data,'outer');tau=np.asarray(meta['tau']);cut=dec.logit(tau)
    with np.load(data/'ci29_ci33fine01'/'pred.npz',allow_pickle=False) as old:
        extra={k:old[k] for k in ['paired_native','paired_flip']}
    z,local,probes,paths,_,_=controls(data,root,y,names,tau,m,end,extra)
    b=z['original']>=cut;replay={};ledger={};changes={}
    for k in ARMS:
        replay[k]=s=stats(y,z[k],cut,b);ref=verified['scores'][k]
        check(s['f1']==ref['f1'] and s['equal_tp']==ref['equal_tp'] and
              s['flip']==[sum(ref['corrected']),sum(ref['harmed'])] and s['by_label']==verified['ledger'][k]['by_label'],k)
        d=ledger[k]=effects(y,b[:,:4],paths['original']['static'][:,:4]>=cut[:4],
                            paths['original']['field'][:,:4]>=cut[:4],z[k][:,:4]>=cut[:4])
        check(all(v==d['common'][tag] for tag,v in verified['ledger'][k]['common'].items() if tag!='correct'),'Ledger')
        diff=np.array(s['each'])-np.array(replay['original']['each']);changes[k]=diff.tolist()
        print(k,s['f1'][::2],s['equal_tp'],'silent',d['silent']['net'],'worst',diff.argmin(),diff.min())
    spec=dict(prior=m['prior'],groups=m['groups'],mirror=.25,tau=m['tau'],reflect=dec.PI.tolist())
    with np.load(root/'pred.npz',allow_pickle=False) as d:
        def src(key):return [d[k+'_'+key] for k in ('original','svcc')]
        fact=factor(src('views'),src('edges'),spec,y,cut,b)
    check(fact['cells']['000']==replay['original'] and fact['cells']['111']==replay['svcc'],'Endpoint drift')
    print('Attribution',fact['contribution']['f1'])
    limits=scope(data)
    for k,d in limits['rows'].items():print('NOT DEPLOYABLE',k,d['f1'][::2],d['equal_tp'])
    return dict(n=len(y),prefixes=len(set(g)),id=ID,source=end['files']['pred.npz'],code=audit.sha(Path(__file__)),
                replay=replay,each_delta=changes,ledger=ledger,diagnostic=fact,certificate=limits,
                caveat='Shapley attribution separates input streams to the decoder, not upstream causal mechanisms. '
                       'Hybrids compare independently trained heads and are never deployable or selected.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);data=p.parse_args().data
    audit.save(data/'ci29_ci33svtrain01'/'attribution.json',run(data))
