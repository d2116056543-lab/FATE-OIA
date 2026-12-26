"""Check incremental ranking after removing what the original student's score predicts."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import isotonic_regression

from ci29_rgb_audit import load, measurement, record, check, sha
from ci29_signal import grouped, r2, predictions


def iso(x, t, fold):
    out = np.empty_like(t)
    for k in np.unique(fold):
        test = fold == k
        for j in range(t.shape[1]):
            scores, inv, counts = np.unique(x[~test, j], return_inverse=True, return_counts=True)
            mean = np.bincount(inv.ravel(), weights=t[~test, j])/counts
            fit = isotonic_regression(mean, weights=counts).x
            out[test,j] = np.interp(x[test,j], scores, fit)
    return out


def remove_linear(x, v, g, f):
    # Other folds' stored ridge predictions saw this fold's targets. Instead regress
    # only on predictions of the SAME frozen fold model, excluding the current group.
    result = np.zeros_like(x)
    for k in np.unique(f):
        m = f == k
        a, b = x[m], v[m]
        ids, idx = np.unique(g[m], return_inverse=True)
        data = np.stack([np.ones_like(a), a, b, a*a, a*b], 1)
        sums = np.zeros((len(ids), *data.shape[1:]))
        np.add.at(sums, idx.ravel(), data)
        n, sx, sy, xx, xy = (data.sum(0)-sums[idx.ravel()]).transpose(1,0,2)
        slope = (xy-sx*sy/n)/np.maximum(1.e-12, xx-sx*sx/n)
        result[m] = b-(sy/n+(a-sx/n)*slope)
    return result


def correlation(x,y):
    a=x-x.mean(0); b=y-y.mean(0)
    return grouped((a*b).sum(0)/np.maximum(1.e-12,np.sqrt((a*a).sum(0)*(b*b).sum(0))))


def tie_pairs(y, x, t, group, fold, values):
    rng = np.random.default_rng(29053)
    n = int(group.max())+1
    draw = np.zeros((1000, n), dtype=np.int16)
    for k in np.unique(fold):
        sub = np.unique(group[fold == k])
        draw[:,sub] = rng.multinomial(len(sub), np.full(len(sub),1./len(sub)),size=len(draw))
    result = {}
    for task, columns in [('action',range(4)), ('reason',range(4,25))]:
        parts = []
        for j in columns:
            for k in range(5):
                pos = np.flatnonzero((fold==k) & y[:,j]); neg = np.flatnonzero((fold==k) & ~y[:,j])
                p,q = np.where((np.abs(x[pos,None,j]-x[neg,j])<=.50) & (group[pos,None]!=group[neg]))
                i, l = pos[p], neg[q]
                parts.append(np.c_[i,l,np.full(len(i), j)])
        a,b,j = np.concatenate(parts).T
        far = np.minimum(abs(t[a,j]),abs(t[b,j])) > .5
        raw = np.stack([.5+.5*np.sign(v[a,j]-v[b,j]) for v in values.values()],axis=1)
        weights = np.c_[np.ones(len(raw)),raw]
        for width in (.25,.50):
            match = abs(x[a,j]-x[b,j])<=width
            for scope,sel in [('all',match),('near',match & ~far),('far',match & far)]:
                mat=weights[sel]
                ga=group[a[sel]]; gb=group[b[sel]]
                boot=np.zeros((len(draw),mat.shape[1]))
                for start in range(0,len(mat),2048):
                    s=slice(start,start+2048)
                    boot+=(draw[:,ga[s]]*draw[:,gb[s]]).astype(float)@mat[s]
                check((boot[:,0]>0).all(),'Empty resample')
                res=boot[:,1:]/boot[:,:1]
                bounds=np.percentile(res,[2.5,97.5],axis=0).T
                v={name:[float(mat[:,i+1].mean()), *bounds[i].tolist()] for i,name in enumerate(values)}
                delta=res[:,2]-res[:,3]
                v['visual_minus_shuffle']=[float(mat[:,3].mean()-mat[:,4].mean()),*np.percentile(delta,[2.5,97.5]).tolist()]
                key=f'{task}_{width}_{scope}'
                result[key]=dict(pairs=len(mat),groups=len(set(ga)|set(gb)),pooled=v)
                print(key,len(mat),np.round(list(v.values()),4).tolist(),flush=True)
    return result


def run(root):
    path = root/'pred.npz'
    check(sha(path)=='1e3dd35d71918dfef392c9f3b95be111ff159901e24d2ca069bae9f518641942','Panel changed')
    a=load(path)
    y,g,f,t,b,tau=[a[k] for k in ('y','group','fold','teacher','base','tau')]
    check(len(set(zip(g,f)))==len(set(g))==2424 and len(b)==2632,'Groups')
    x=b-np.log(tau/(1-tau))
    m=iso(x,t,f)
    lin=predictions(x,t,f)['same_score']
    result=dict(train_only=True,script=sha(Path(__file__)),input=sha(path),draws=1000,seed=29053,
                linear=grouped(r2(t-x,lin-x)),isotonic=grouped(r2(t-x,m-x)),readouts={},
                warning='Conditional diagnostic on a legacy calibration panel. Fixed predictions, pooled within-fold pairs. Not independent evaluation.')
    print('score-only linear / isotonic R2',result['linear'],result['isotonic'])
    base_tp=((x>=0)&y).sum(0)
    ranks={'base':x,'teacher':t-m}
    for name,v in zip(['visual','shuffle','label'],np.split(a['mapped'],4,axis=1)):
        r=remove_linear(x,v,g,f)
        ranks[name]=r
        row=dict(r2_iso=grouped(r2(t-m,r)), r2_linear=grouped(r2(t-lin,r)), rho=correlation(t-m,r))
        for scale in (.10,.25):
            z=x+scale*r
            _, by_label, metrics=measurement(y,z,0.)
            order=np.argsort(-z,axis=0,kind='stable')
            tp=(np.take_along_axis(y,order,axis=0)*(np.arange(len(y))[:,None]<(x>=0).sum(0))).sum(0)-base_tp
            row[str(scale)]=dict(f1=metrics,map=grouped(by_label['ap']),equal_tp=[int(tp[:4].sum()),int(tp[4:].sum())])
        print(name,row,flush=True)
        result['readouts'][name]=row
    result['matching']=tie_pairs(y,x,t,g,f,ranks)
    record(root/'residual.json',json.dumps(result,indent=2,allow_nan=False).encode())


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    run(parser.parse_args().root)
