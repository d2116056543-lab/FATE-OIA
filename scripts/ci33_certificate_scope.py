"""Check directional certificate failures and score-conditioned associations on the pilot only."""
import argparse
from pathlib import Path

import numpy as np
import ci33_certificate as cert
from ci33_lift_verify import audit,archive,axis,check,dec,read,digest


def diagnose(data):
    c,o=[archive(data,data/'ci33_lift01',k) for k in ('cal','outer')]
    fit=cert.calibrate(cert.features(c['views']['live']),cert.target(c['y']))
    v=o['views']['live'];z=o['live'];cut=dec.logit(o['tau']);y=o['y'];b=z>=cut
    p=cert.posterior(cert.features(v),fit)
    check(digest(p.tolist())==read(data/'ci33_certificate.json')['probabilities'],'Interval drift')
    t=cert.project(v,o['spec'],p,'interval');pred=t>=cut
    same=(b[:,2:4]==y[:,2:4]);flip=b[:,2:4]!=pred[:,2:4]
    _,s,r=cert.events(y);silent=~(s|r)
    raised=flip&pred[:,2:4];lowered=flip&~pred[:,2:4]
    features=cert.features(v)
    field=v.copy()
    with np.load(data/'ci33_ground01'/'outer.npz',allow_pickle=False) as d:
        np.testing.assert_array_equal(d['names'],o['names']);field[:,:,:4]=d['field'][:,:,:4]
    coarse=axis.read(field[:,0],field[:,1],o['spec']);static=o['z']['static']
    stats=dict(margin=z[:,2:4]-cut[2:4],live_minus_coarse=z[:,2:4]-coarse[:,2:4],
               live_minus_static=z[:,2:4]-static[:,2:4],static=static[:,2:4]-cut[2:4],
               view_gap=abs(v[:,0,2:4]-v[:,1,[3,2]]),support=features[:,:,0],restriction=features[:,:,3])
    groups={};indices={}
    for key,sub in [('up',raised),('down',lowered)]:
        for tag,mask in [('marked_fix',~silent&~same),('marked_harm',~silent&same),
                         ('silent_fix',silent&~same),('silent_harm',silent&same)]:
            selected=mask&sub;indices[key+'_'+tag]=selected
            groups[key+'_'+tag]=dict(n=int(selected.sum()),by_side=selected.sum(0).tolist(),
                 median={k:float(np.median(v[selected])) for k,v in stats.items()} if selected.any() else {})
    for key,expected in [('marked_fix',30),('marked_harm',17),('silent_fix',3),('silent_harm',28)]:
        check(sum(groups[tag+'_'+key]['n'] for tag in ['up','down'])==expected,'Direction')
    return o,groups,indices


def summarize(x,res,block,mask):
    a=np.zeros_like(x,dtype=float);u=np.zeros(len(x));n=0
    for j in range(8):
        m=(block==j)&mask
        if m.sum()<2:continue
        a[m]=x[m]-x[m].mean(0);u[m]=res[m]-res[m].mean();n+=int(m.sum())
    denom=np.linalg.norm(a,axis=0)*np.linalg.norm(u)
    return dict(n=n,corr=[float(t/h) if h>1.e-12 else None for t,h in zip(u@a,denom)])


def run(data):
    o,groups,ids=diagnose(data);v=o['views']['live'];z=o['live'];y=o['y'];corr={}
    for j in range(4):
        owner=np.array([0]*3+[1]*6+[2]*3+[3]*3+[2]*3+[3]*3)
        silent=~y[:,4:][:,owner==j].any(1)
        src=v[:,0,4:];mirror=v[:,1,dec.PI[4:]];scores=dec.logit(.75*dec.sigmoid(src)+.25*dec.sigmoid(mirror))
        block=np.empty(len(y),int)
        for n,b in enumerate(np.array_split(np.argsort(z[:,j],kind='stable'),8)):block[b]=n
        groups_j={}
        for role,m in [('support',(owner==j)&(np.arange(21)<15)),('restriction',(owner==j)&(np.arange(21)>=15))]:
            if not m.any():continue
            x=np.stack((scores[:,m].max(1),np.logaddexp.reduce(scores[:,m],1),
                       np.minimum(src[:,m],mirror[:,m]).max(1),abs(src[:,m]-mirror[:,m]).mean(1)),1)
            groups_j[role]={k:summarize(x,y[:,j]-dec.sigmoid(z[:,j]),block,mask) for k,mask in
                            [('all',np.ones(len(y),bool)),('marked',~silent),('silent',silent)]}
        corr[str(j)]=groups_j
    return dict(n=len(y),directions=groups,corr=corr,measures=['max','logsumexp','view_min_peak','view_disagreement'],
                source=o['source'],code=audit.sha(Path(__file__)),
                scope='Descriptive only. Center each feature and y-sigmoid(action) inside eight score bins and '
                      'the stated retrospective stratum. Neither an independence test nor a predictor.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);data=p.parse_args().data
    report=run(data);audit.save(data/'ci33_certificate_scope.json',report)
    print({k:v['n'] for k,v in report['directions'].items()})
    for j,rec in report['corr'].items():
        for k,d in rec.items():print(j,k,[round(row['corr'][0],4) if row['corr'][0]!=None else None for row in d.values()])
