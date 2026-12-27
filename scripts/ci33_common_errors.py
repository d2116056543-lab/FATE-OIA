"""Separate action-refinement damage from errors already present before the action read."""
import argparse
from pathlib import Path

import numpy as np
from ci33_lift_verify import archive
from ci33_full_verify import RUN,check_inputs
from ci33_ground_verify import OWNER,axis,dec,audit,read,check,count
from ci33_reflection import fixed_volume


def ledger(spec,y,coarse,live,static):
    assert np.array_equal(live[:,:,4:],static[:,:,4:])
    def decode(v):return axis.read(v[:,0],v[:,1],spec)
    z=decode(live);s=decode(static);e=decode(coarse);cut=dec.logit(spec['tau']);b=z>=cut;st=s>=cut
    mid=live.copy();mid[:,:,:4]=coarse[:,:,:4];q=decode(mid)
    # The common terminal message is not recomputed from the alternative action.
    raw=lambda v:dec.combine(v[:,0].astype(float),v[:,1].astype(float))
    np.testing.assert_allclose(z[:,:4]-q[:,:4],raw(live)-raw(coarse),rtol=0,atol=2.e-12)
    np.testing.assert_allclose(z[:,:4]-s[:,:4],raw(live)-raw(static),rtol=0,atol=2.e-12)
    table={}
    for k,x in [('live',z),('static',s),('coarse_actions',q),('coarse_all',e)]:
        a=x>=cut;tp=(fixed_volume(x,b)&y).astype(int)-(b&y).astype(int)
        table[k]=dict(f1=count(y,a),quota=[int(tp[:,:4].sum()),int(tp[:,4:].sum())])
    detail=[]
    for j in range(4):
        t=y[:,j];l=b[:,j];a=st[:,j];before=q[:,j]>=cut[j];agree=l==a;err=agree&(l!=t)
        fixed=err&(before==t);lost=agree&(l==t)&(before!=t);both_wrong=err&(before!=t)
        assert (l!=t).sum()==(l!=a).astype(bool)[l!=t].sum()+fixed.sum()+both_wrong.sum()
        annotated=y[:,4:][:,OWNER==j].any(1)
        def counts(mask):return [int((mask&u).sum()) for u in [t,~t]]
        def changes(u,v,sel):
            gap=u-v;return dict(n=int(sel.sum()),mean=float(gap[sel].mean()),
                               quantiles=np.quantile(gap[sel],[.1,.5,.9]).tolist(),
                               rate_up=float((gap[sel]>0).mean()))
        near=abs(.5*(s[:,j]+z[:,j])-cut[j])<=.75
        detail.append(dict(common=counts(err),common_coarse_correct=counts(fixed),common_coarse_wrong=counts(both_wrong),
                           common_right_coarse_wrong=counts(lost),common_wrong_unmarked=counts(both_wrong&~annotated),
                           query_disagreement=int((l!=a).sum()),static_rescue=counts((l!=a)&(l!=t)),
                           static_damage=counts((l!=a)&(l==t)),live_higher_count=int((l&~a).sum()),
                           static_higher_count=int((~l&a).sum()),
                           all=changes(z[:,j],s[:,j],np.ones_like(l)),boundary=changes(z[:,j],s[:,j],near),
                           early=changes(z[:,j],q[:,j],near)))
    return dict(n=len(y),scores=table,action=detail,baseline_errors=int((b[:,:4]!=y[:,:4]).sum()),
                totals={k:np.sum([r[k] for r in detail],axis=0).tolist() for k in ['common','common_coarse_correct',
                        'common_coarse_wrong','common_right_coarse_wrong','static_rescue','static_damage',
                        'live_higher_count','static_higher_count']})


def run(data):
    parts={};sources={}
    for part in ['cal','outer']:
        r=archive(data,data/'ci33_lift01',part)
        with np.load(data/'ci33_ground01'/(part+'.npz'),allow_pickle=False) as a:
            np.testing.assert_array_equal(a['names'],r['names']);field=a['field']
        parts[part]=ledger(r['spec'],r['y'],field,r['views']['live'],r['views']['static']);sources[part]=r['source']
    root=data/'ci33_jec_reference01';h=read(root/'verified.json');m=read(root/'manifest.json')
    _,y,g,names,*_=check_inputs(data,data/RUN);sources['development']=audit.sha(root/'outputs.npz')
    check(h['bit_mismatch']==0 and h['source']==sources['development'] and m['head']==audit.sha(data/RUN/'epoch_12.pth'),'Mismatch')
    with np.load(root/'outputs.npz',allow_pickle=False) as a:
        np.testing.assert_array_equal(a['names'],names)
        parts['development']=ledger(m['spec'],y,a['global'],a['live'],a['static'])
    for k,v in parts.items():
        print(k,v['totals'],[round(j['boundary']['mean'],4) for j in v['action']],v['scores']['coarse_actions'])
    return dict(parts=parts,sha=sources,code=audit.sha(Path(__file__)),
                scope='Each pair of counts is [true positive label, true negative label], not TP/FP of the model. '
                      'An error common to two queries does not imply an information limit. Different populations and '
                      'checkpoints are confounded. Coarse action replacement keeps the original signed reason message.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);d=p.parse_args().data
    audit.save(d/'ci33_lift01'/'common_errors.json',run(d))
