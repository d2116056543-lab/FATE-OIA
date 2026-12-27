"""Audit common offsets vs conditional discrimination. No parameters are sent to inference."""
import argparse
from pathlib import Path
import numpy as np
from ci33_geo_verify import b,PARTS,validate


def decompose(old,delta,target,cut,groups):
    bits=old>=cut;zero=np.zeros_like(old);ref=(bits&target).astype(int)
    common=np.broadcast_to(delta.mean(0),delta.shape);res=delta-common
    def detail(dx):
        z=old+dx;pred=z>=cut;change=pred!=bits;correct=change&(pred==target)
        equal=(b.fixed_volume(z,bits)&target).astype(int)-ref
        return dict(fix=int(correct.sum()),harm=int(change.sum()-correct.sum()),
                    raised=int((change&pred).sum()),lowered=int((change&~pred).sum()),
                    same_as_geo=int((pred!=(old+delta>=cut)).sum()),
                    bce=float((np.logaddexp(0.,z)-target*z).mean()),
                    equal=equal.sum(0).tolist(),prefix=b.sign_test(equal.sum(1),groups))
    contrasts={k:detail(dx) for k,dx in [('old',zero),('geo',delta),('mean',common),('demean',res)]}
    b.check(contrasts['mean']['equal']==[0,0] and contrasts['geo']['equal']==contrasts['demean']['equal'],'Translation changed ranking')
    # Test positive/negative ordering inside near-score, different-source pairs only.
    pairs=[]
    for j in range(2):
        z=old[:,j];t=target[:,j];loc=np.abs(z-cut[j])<=.5
        pos=np.flatnonzero(loc&t);neg=np.flatnonzero(loc&~t)
        i,l=np.where((np.abs(z[pos,None]-z[None,neg])<=.1)&(groups[pos,None]!=groups[None,neg]))
        a=pos[i];c=neg[l]
        def win(x):
            d=x[a]-x[c];return float(((d>0)+.5*(d==0)).mean()) if len(d) else None
        pairs.append(dict(n=len(a),base=win(z),residual=win(delta[:,j]),live=win(z+delta[:,j])))
    return dict(squared_mean_share=float(np.square(common).sum()/np.square(delta).sum()),
                fraction_positive=float((delta>0).mean()),q=np.quantile(delta,[0,.05,.5,.95,1],axis=0).tolist(),
                contrasts=contrasts,near=pairs)


def run(data,root):
    parent,m,_,e=validate(data,root);out={}
    with np.load(parent/'pred.npz',allow_pickle=False) as f,np.load(root/'pred.npz',allow_pickle=False) as d:
        for part in PARTS:
            _,meta,y,groups,names=b.cond.load(data,part);key=part+'_';cut=b.dec.logit(meta['tau'])[2:4]
            np.testing.assert_array_equal(d[key+'names'],names);np.testing.assert_array_equal(d[key+'y'],y)
            v=f[key+'original_views'];old=b.dec.signed_readout(v[:,0],v[:,1],f['original_edges'],m['prior'])[:,2:4]
            def read(arm):
                w=d[key+arm].astype(float);return .75*w[:,0]+.25*w[:,1,::-1]
            delta=read('geo');out[part]={}
            for arm in ['geo','no_safe','no_geo','shuffled_geo','static','replace_shuffled','replace_static']:
                diff=read(arm);r=decompose(old,diff,y[:,2:4],cut,np.asarray(groups));out[part][arm]=r
                r['mean_abs_from_geo']=float(abs(diff-delta).mean())
                r['bits_from_geo']=int(((old+delta>=cut)!=(old+diff>=cut)).sum())
            print(part,out[part]['geo'])
    return dict(parts=out,source=e['files']['pred.npz'],scope='Post hoc diagnostic only. Means use evaluation outputs, never deploy.')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--data',type=Path,required=True);args=parser.parse_args()
    root=args.data/'ci29_ci33geo01';b.audit.save(root/'offset_audit.json',run(args.data,root))
